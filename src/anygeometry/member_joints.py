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


def declare_member_contacts(model,contacts,check,*,sheet_target_ids=(), intent=ConnectionIntent.CONNECT, touching=()):
    """Contacts carry exact parent parameters; topology supplies the station.

    ``touching`` are the contacts of members that lie in the plane of the plate and only touch it, with their stations. The
    others get their records as without them, one joint for each station that they had by themselves: ``contacts`` can
    give it as a third item. Then a member that touches a plate gets a record of its own, unless it has one to that
    plate, or to another of its sheet, there; one junction has them all. Members that had a vertex each share one after
    that, so where the model is connected again they are one joint, which can add records but takes none away. A junction
    there that an earlier one has in it, with all its members, sheets and attachments, is not made."""
    from .member_arrangements import MemberRootContact

    def plates(vertex,face_id):
        """The faces of a contact at a vertex, by their sheet or by themselves."""
        incident={face for edge in model.edges_using_vertex(vertex) for face in model.faces_using_edge(edge)}
        found={}
        for face in sorted({ref.id for ref in model.resolve_ref(EntityRef('face',face_id))}&incident):
            for sheet in {model.face_uses[use].sheet_id for use in model._face_structural_uses.get(face,())} or {None}:
                found.setdefault(('sheet',sheet) if sheet is not None else ('face',face),[]).append(face)
        return found

    searched,touched={},{}
    for contact,vertex in touching:
        touched.setdefault(vertex,[]).append(contact)
    grouped={}
    for contact,vertex,*own in contacts:
        members,faces,authored_faces,tolerance=grouped.setdefault(
            (vertex,*(own or (vertex,))),(set(),set(),set(),contact.world_tolerance))
        members.update(contact.member_parameters)
        if contact.face_id is not None:
            descendants = {ref.id for ref in model.resolve_ref(EntityRef('face',contact.face_id))}
            faces.update(descendants)
            if type(contact) is MemberRootContact:
                authored_faces.update(descendants)

    def through(member,parameter,sheet,face,uv,residual,tolerance):
        sheet_target=sheet in sheet_target_ids
        kind=(AttachmentKind.MEMBER_ENDPOINT_ON_SHEET if parameter in (0.,1.)
              else AttachmentKind.MEMBER_CROSS_SHEET) if sheet_target else AttachmentKind.MEMBER_THROUGH_FACE
        return model.ensure_attachment(member,kind,
            AttachmentTargetKind.SHEET if sheet_target else AttachmentTargetKind.FACE,
            sheet if sheet_target else face,ParameterRange(parameter,parameter),
            tuple(ParameterRange(float(value),float(value)) for value in uv),
            sheet_id=sheet,connection_intent=intent,
            evidence=AttachmentEvidence.EXACT,max_residual=residual,tolerance_used=tolerance,
            metadata={'face_sequence':[face]},
            provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'})

    def joint(vertex,parameters,faces,authored_faces,tolerance):
        """The attachments of one joint: with its members, its sheets, and what each member is attached to; or None."""
        position=model.vertex_position(vertex)
        incident={face for edge in model.edges_using_vertex(vertex) for face in model.faces_using_edge(edge)}
        faces.intersection_update(incident)
        sheets={sheet for face in faces for use in model._face_structural_uses.get(face,())
                for sheet in (model.face_uses[use].sheet_id,)}
        selected={}
        for face in sorted(faces):
            for use in model._face_structural_uses.get(face,()):
                selected.setdefault(model.face_uses[use].sheet_id,face)
        attachments,attached=[],[]
        # A bend in one continuous axis is topology, not a structural joint.
        if len({member for member,_parameter in parameters}) == 1 and not faces:
            values=sorted(parameter for _member,parameter in parameters)
            if (len(values)==1 or max(values)-min(values)<=model.tolerance.parameter
                    or all(min(abs(value),abs(value-1.))<=model.tolerance.parameter for value in values)):
                return None
        endpoint=any(parameter in (0.,1.) for _member,parameter in parameters)
        for member,parameter in sorted(parameters):
            residual=float(np.linalg.norm(_member_point(model,member,parameter)-position))
            if residual>tolerance:
                raise GeometryError('canonical member contact exceeds its qualified tolerance')
            targets=[(sheet,face) for sheet,face in sorted(selected.items())]
            targets.extend((None,face) for face in sorted(faces)
                           if not model._face_structural_uses.get(face))
            for sheet,face in targets:
                target_residual = residual
                if face in authored_faces:
                    from .attachment_stations import certified_angular_attachment_station

                    uv, chart_residual = certified_angular_attachment_station(model, face, position, tolerance)
                    target_residual = max(residual, chart_residual)
                else:
                    uv=model.face_local_uv(face,position)
                    require_route_station(model,face,position,uv,tolerance,member_id=member)
                attachments.append(through(member,parameter,sheet,face,uv,target_residual,tolerance))
                attached.append((member,parameter,('sheet',sheet) if sheet is not None else ('face',face)))
        members=tuple(sorted({member for member,_ in parameters}))
        if len(members)==2 and endpoint:
            source=next((member,parameter) for member,parameter in sorted(parameters)
                        if parameter in (0.,1.))
            target=next((member,parameter) for member,parameter in sorted(parameters)
                        if member!=source[0])
            # A closed source axis contributes distinct parent occurrences 0
            # and 1 at the same station. Retain both in attachment evidence;
            # selecting just the first leaves the second junction use uncovered.
            # Keep the established source member and target selection unchanged.
            for occurrence in sorted(parameters):
                if occurrence[0] != source[0] or occurrence[1] not in (0., 1.):
                    continue
                attachments.append(model.ensure_attachment(occurrence[0],AttachmentKind.MEMBER_ENDPOINT_ON_MEMBER,
                    AttachmentTargetKind.MEMBER,target[0],ParameterRange(occurrence[1],occurrence[1]),
                    (ParameterRange(target[1],target[1]),),connection_intent=intent,
                    evidence=AttachmentEvidence.EXACT,max_residual=float(np.linalg.norm(
                        _member_point(model,*occurrence)-_member_point(model,*target))),tolerance_used=tolerance,
                    provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'}))
        return parameters,sheets,attachments,attached

    def recorded(member,parameter,vertex,sheet,face,tolerance):
        """An attachment like the one of :func:`through` that the member has already at that vertex, also to another face of
        the sheet; for example from ``apply_imprint``, or from before the member was turned. Or None."""
        faces={other for edge in model.edges_using_vertex(vertex) for other in model.faces_using_edge(edge)
               if any(model.face_uses[use].sheet_id==sheet for use in model._face_structural_uses.get(other,()))} | {face}
        position=model.vertex_position(vertex)
        def there(item):
            on=item.metadata.get('face_sequence',()) if item.target_kind is AttachmentTargetKind.SHEET else (item.target_id,)
            uv=tuple(value.start for value in item.target_parameters)
            try:
                return (len(uv)==2 and all(value.start==value.end for value in (item.member_range,*item.target_parameters))
                        and abs(item.member_range.start-parameter)<=model.tolerance.parameter
                        and any(np.linalg.norm(model.face_point(other,*uv)-position)<=tolerance for other in on if other in faces))
            except GeometryError:
                return False
        kinds,target,targets=(((AttachmentKind.MEMBER_ENDPOINT_ON_SHEET,AttachmentKind.MEMBER_CROSS_SHEET),AttachmentTargetKind.SHEET,{sheet})
                              if sheet in sheet_target_ids else ((AttachmentKind.MEMBER_THROUGH_FACE,),AttachmentTargetKind.FACE,faces))
        return next((item.id for item in map(model.attachments.get,sorted(model._member_attachments.get(member,())))
                     if item.kind in kinds and item.target_kind is target and item.target_id in targets and item.connection_intent==intent
                     and item.member_range is not None and there(item)),None)

    def touch(vertex,contact,attached):
        """The attachments of a contact that only touches, for the members without one there."""
        position=model.vertex_position(vertex)
        for member,parameter in sorted(contact.member_parameters):
            residual=float(np.linalg.norm(_member_point(model,member,parameter)-position))
            if residual>contact.world_tolerance:
                raise GeometryError('canonical member contact exceeds its qualified tolerance')
            for target,options in sorted(plates(vertex,contact.face_id).items()):
                if any(other==member and to==target and abs(value-parameter)<=model.tolerance.parameter
                       for other,value,to in attached):
                    continue
                # The common vertex is the joint; without parameters of the plate there is no record of it.
                found=next(((face,uv) for face in options if (uv:=outline_station(
                    model,face,vertex,contact.world_tolerance,searched)) is not None),None)
                if found is not None:
                    attached.append((member,parameter,target))
                    sheet=target[1] if target[0]=='sheet' else None
                    known=recorded(member,parameter,vertex,sheet,found[0],contact.world_tolerance)
                    yield (member,parameter),target,(known if known is not None else through(
                        member,parameter,sheet,*found,residual,contact.world_tolerance))

    def junction(parameters,sheets,attachments):
        uses=tuple(JunctionMemberUse(member,ParameterRange(parameter,parameter)) for member,parameter in sorted(parameters))
        kind=(JunctionKind.MULTI_WAY if len(parameters)+len(sheets)>2 else
              JunctionKind.ENDPOINT if all(parameter in (0.,1.) for _member,parameter in parameters)
              else JunctionKind.CROSSING)
        if len(uses)+len(sheets)>=2:
            model.ensure_junction(kind,
                uses,sheet_ids=tuple(sorted(sheets)),attachment_ids=tuple(attachments),
                connection_intent=intent,
                provenance={'contract':'ANYGEOMETRY_ANALYTIC_MEMBER_JOINT_V1'})

    def covered(parameters,sheets,attachments):
        uses={JunctionMemberUse(member,ParameterRange(parameter,parameter)) for member,parameter in parameters}
        return any(item.connection_intent==intent and sheets<=set(item.sheet_ids)
                   and uses<=set(item.member_uses) and set(attachments)<=set(item.attachment_ids)
                   for item in map(model.junctions.get,sorted(model._member_junctions.get(min(parameters)[0],()))))

    stations={}
    for (vertex,own),group in sorted(grouped.items(),key=lambda item: item[0]):
        stations.setdefault(vertex,[]).append(group)
    for vertex in sorted({*stations,*touched}):
        members,sheets,attachments,attached={},set(),[],[]
        for group in stations.get(vertex,()):
            check()
            found=joint(vertex,*group)
            if found is None:
                continue
            if vertex not in touched:
                junction(*found[:3])
                continue
            members.update(dict.fromkeys(found[0]));sheets|=found[1];attachments+=found[2];attached+=found[3]
        for contact in touched.get(vertex,()):
            check()
            for (member,parameter),(kind,target),attachment in touch(vertex,contact,attached):
                if not any(other==member and abs(value-parameter)<=model.tolerance.parameter for other,value in members):
                    members[member,parameter]=None
                attachments.append(attachment)
                if kind=='sheet':
                    sheets.add(target)
        if members and vertex in touched and not covered(members,sheets,attachments):
            junction(members,sheets,attachments)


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
