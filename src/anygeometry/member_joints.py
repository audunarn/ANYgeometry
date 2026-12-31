"""Explicit structural relations for atomically prepared member topology."""
import numpy as np
from .entities import EntityRef
from .structural import (AttachmentKind, AttachmentTargetKind, AttachmentEvidence,
    ConnectionIntent, JunctionKind, JunctionMemberUse, ParameterRange, Orientation)
from .errors import GeometryError
from .attachment_stations import outline_station, require_route_station


def _member_point(model,member_id,parameter):
    for identifier in model.members[member_id].edge_use_ids:
        use=model.member_edge_uses[identifier]
        if use.parent_range.contains(parameter,tolerance=model.tolerance.parameter):
            local=(parameter-use.parent_range.start)/use.parent_range.length
            if use.orientation is Orientation.REVERSED:
                local=1-local
            return model.sample_edge(use.edge_id,np.asarray((min(1.,max(0.,local)),)))[0]
    raise GeometryError('joint parameter is outside the member axis')


def declare_member_contacts(model,contacts,check,*,sheet_target_ids=(), intent=ConnectionIntent.CONNECT, only_touches=None):
    """Contacts carry exact parent parameters; topology supplies the station.

    ``only_touches(contact)`` says that a member lies in the plane of the plate and only touches it. Where such members
    meet two others, those two are attached to each other as they are without them; and of the plates of one sheet, one that
    is met in another way goes before one that is only touched."""
    from .member_arrangements import MemberRootContact

    grouped={}
    meeting={}
    touches={}
    def touched(contact):
        """Whether it only touches, and the faces that came from its face."""
        if id(contact) not in touches:
            only=only_touches is not None and contact.face_id is not None and only_touches(contact)
            touches[id(contact)]=(only,() if contact.face_id is None else
                                  {ref.id for ref in model.resolve_ref(EntityRef('face',contact.face_id))})
        return touches[id(contact)]
    for contact,vertex in contacts:
        meeting.setdefault(vertex,[]).append(contact)
        members,faces,authored_faces,tolerance=grouped.setdefault(vertex,(set(),set(),set(),contact.world_tolerance))
        members.update(contact.member_parameters)
        if contact.face_id is not None:
            descendants = {ref.id for ref in model.resolve_ref(EntityRef('face',contact.face_id))}
            faces.update(descendants)
            if type(contact) is MemberRootContact:
                authored_faces.update(descendants)
    for vertex,(parameters,faces,authored_faces,tolerance) in sorted(grouped.items()):
        check()
        position=model.vertex_position(vertex)
        incident={face for edge in model.edges_using_vertex(vertex) for face in model.faces_using_edge(edge)}
        faces.intersection_update(incident)
        sheets={sheet for face in faces for use in model._face_structural_uses.get(face,())
                for sheet in (model.face_uses[use].sheet_id,)}
        order=sorted(faces)
        mixed=len(order)>1 and bool(sheets) and any(touched(contact)[0] for contact in meeting[vertex])
        def plates(member):
            """The plate of each sheet for a member: one that it meets, before one that another member meets."""
            choice=order
            if mixed:
                met=[(faces_,member in {item for item,_ in contact.member_parameters}) for contact in meeting[vertex]
                     for only,faces_ in (touched(contact),) if not only]
                choice=sorted(order,key=lambda face: min((not own for faces_,own in met if face in faces_),default=2))
            selected={}
            for face in choice:
                for use in model._face_structural_uses.get(face,()):
                    selected.setdefault(model.face_uses[use].sheet_id,face)
            return selected
        selected={} if mixed else plates(None)
        only_touched={face for face in faces if all(
            only for only,faces_ in map(touched,meeting[vertex]) if face in faces_)}
        attachments=[]
        # A bend in one continuous axis is topology, not a structural joint.
        if len({member for member,_parameter in parameters}) == 1 and not faces:
            values=sorted(parameter for _member,parameter in parameters)
            if (len(values)==1 or max(values)-min(values)<=model.tolerance.parameter
                    or all(min(abs(value),abs(value-1.))<=model.tolerance.parameter for value in values)):
                continue
        endpoint=any(parameter in (0.,1.) for _member,parameter in parameters)
        for member,parameter in sorted(parameters):
            residual=float(np.linalg.norm(_member_point(model,member,parameter)-position))
            if residual>tolerance:
                raise GeometryError('canonical member contact exceeds its qualified tolerance')
            targets=sorted((plates(member) if mixed else selected).items())
            targets.extend((None,face) for face in sorted(faces)
                           if not model._face_structural_uses.get(face))
            for sheet,face in targets:
                target_residual = residual
                if face in authored_faces:
                    from .attachment_stations import certified_angular_attachment_station

                    uv, chart_residual = certified_angular_attachment_station(model, face, position, tolerance)
                    target_residual = max(residual, chart_residual)
                else:
                    if face in only_touched:
                        # The shared vertex is the joint; without parameters there is no record of it.
                        others=[other for other in order if other!=face and other in only_touched and any(
                            model.face_uses[use].sheet_id==sheet for use in model._face_structural_uses.get(other,()))]
                        face,uv=next(((option,uv) for option in (face,*others)
                                      if (uv:=outline_station(model,option,position,tolerance)) is not None),(face,None))
                        if uv is None:
                            sheets.discard(sheet)
                            continue
                    else:
                        uv=model.face_local_uv(face,position)
                        require_route_station(model,face,position,uv,tolerance,member_id=member)
                sheet_target=sheet in sheet_target_ids
                at_endpoint=parameter in (0.,1.)
                kind=(AttachmentKind.MEMBER_ENDPOINT_ON_SHEET if at_endpoint
                      else AttachmentKind.MEMBER_CROSS_SHEET) if sheet_target else AttachmentKind.MEMBER_THROUGH_FACE
                attachments.append(model.ensure_attachment(member,kind,
                    AttachmentTargetKind.SHEET if sheet_target else AttachmentTargetKind.FACE,
                    sheet if sheet_target else face,ParameterRange(parameter,parameter),
                    tuple(ParameterRange(float(value),float(value)) for value in uv),
                    sheet_id=sheet,connection_intent=intent,
                    evidence=AttachmentEvidence.EXACT,max_residual=target_residual,tolerance_used=tolerance,
                    metadata={'face_sequence':[face]},
                    provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'}))
        members=tuple(sorted({member for member,_ in parameters}))
        pair=parameters
        if len(members)>2 and endpoint:
            pair={item for contact in meeting[vertex] if not touched(contact)[0] for item in contact.member_parameters}
        if len({member for member,_ in pair})==2 and any(parameter in (0.,1.) for _member,parameter in pair):
            source=next((member,parameter) for member,parameter in sorted(pair)
                        if parameter in (0.,1.))
            target=next((member,parameter) for member,parameter in sorted(pair)
                        if member!=source[0])
            # A closed source axis contributes distinct parent occurrences 0
            # and 1 at the same station. Retain both in attachment evidence;
            # selecting just the first leaves the second junction use uncovered.
            # Keep the established source member and target selection unchanged.
            for occurrence in sorted(pair):
                if occurrence[0] != source[0] or occurrence[1] not in (0., 1.):
                    continue
                attachments.append(model.ensure_attachment(occurrence[0],AttachmentKind.MEMBER_ENDPOINT_ON_MEMBER,
                    AttachmentTargetKind.MEMBER,target[0],ParameterRange(occurrence[1],occurrence[1]),
                    (ParameterRange(target[1],target[1]),),connection_intent=intent,
                    evidence=AttachmentEvidence.EXACT,max_residual=float(np.linalg.norm(
                        _member_point(model,*occurrence)-_member_point(model,*target))),tolerance_used=tolerance,
                    provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'}))
        uses=tuple(JunctionMemberUse(member,ParameterRange(parameter,parameter)) for member,parameter in sorted(parameters))
        kind=(JunctionKind.MULTI_WAY if len(parameters)+len(sheets)>2 else
              JunctionKind.ENDPOINT if all(parameter in (0.,1.) for _member,parameter in parameters)
              else JunctionKind.CROSSING)
        if len(uses)+len(sheets)>=2:
            model.ensure_junction(kind,
                uses,sheet_ids=tuple(sorted(sheets)),attachment_ids=tuple(attachments),
                connection_intent=intent,
                provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'})


def declare_member_boundaries(model,selected_members,check,*,intent=ConnectionIntent.CONNECT):
    """Retain each exact parent interval on its canonical shell edge."""
    selected=set(selected_members)
    for use in sorted(model.member_edge_uses.values(),key=lambda item:item.id):
        if use.member_id not in selected:
            continue
        faces=tuple(model.faces_using_edge(use.edge_id))
        sheets=tuple(model.sheets_using_edge(use.edge_id))
        if not faces:
            continue
        check()
        tolerance=model.tolerance.effective_length(model.edge_length(use.edge_id))
        attachment=model.ensure_attachment(use.member_id,AttachmentKind.MEMBER_ON_FACE_BOUNDARY,
            AttachmentTargetKind.EDGE,use.edge_id,use.parent_range,(ParameterRange(0.,1.),),
            connection_intent=intent,evidence=AttachmentEvidence.EXACT,
            max_residual=0.,tolerance_used=tolerance,
            provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'})
        if sheets:
            model.ensure_junction(JunctionKind.OVERLAP,(JunctionMemberUse(use.member_id,use.parent_range),),
                sheet_ids=sheets,attachment_ids=(attachment,),connection_intent=intent,
                provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'})
