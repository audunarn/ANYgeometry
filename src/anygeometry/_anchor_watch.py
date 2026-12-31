"""A shortcut before the anchor guard of the boundary sampling: whether nothing at all it reads has changed.

``prepared_material_curvilinear._sampling_anchor_context`` pins several modules, their functions and some classes at
every step of a sampling. ``watch`` takes hold of every namespace that reading asks for a name, whole and in its order,
and of every function, descriptor and keyword dictionary it opens. The function it returns tells whether they all are
the very same objects still. Then the reading would find what it found before. The answer False means nothing: the
guard then reads and compares as always, so it refuses what it always refused and nothing else.

Only identities are compared, and only exact strings are accepted as names, so no code of a caller can run here:
no comparison, no hash and no attribute hook. For the same reason these two functions ask no namespace for a name of
their own; all they use are variables of ``_make``. Python's own import system is taken as given.
"""


def _make():
    from itertools import repeat
    from operator import attrgetter, is_
    import sys
    import types
    from . import _class_metadata as metadata

    kind, every, each, size, row, number = type, all, map, len, tuple, id
    record, text, static, class_wide, managed = dict, str, staticmethod, classmethod, property
    function, module = types.FunctionType, types.ModuleType
    namespace_of, added_by_python = metadata._NAMESPACE, metadata.python_entry
    system, tools, rules = sys.__dict__, types.__dict__, metadata.__dict__
    package_name = __package__
    names = ('nurbs_domain', 'nurbs_section_faces', 'branch_predicates', 'support_curves', 'surface_capabilities',
             'material_arrangement', 'section_chart', 'trimmed_charts')
    # as in the reading: the place of the module and the name of the class; 8 is the reading's own module
    class_places = ((5, 'MaterialDomain'), (1, '_Chart'), (2, '_Arc'), (8, 'PlaneNurbsCurve'), (6, 'SectionChart'),
                    (4, 'SurfaceCapabilities'), (4, 'JacobianBounds'), (7, 'TrimmedSurfaceChart'))
    own = ('_sampling_anchor_arithmetic', '_sampling_anchor_eligible', '_sampling_anchor_context')
    fields = tuple(each(attrgetter, ('__code__', '__defaults__', '__kwdefaults__')))
    accessors = tuple(each(attrgetter, ('fget', 'fset', 'fdel')))
    inner = attrgetter('__func__')

    def never():
        return False

    def watch(reading):
        """A function telling whether nothing ``reading``, the anchor context, reads has changed since now."""
        held = {}

        def keep(space):
            """Hold a namespace; whether all its names are exact strings."""
            if number(space) not in held:
                held[number(space)] = space, size(space), row(space), row(space.values())
            return every(each(is_, each(kind, held[number(space)][2]), repeat(text)))
        home, builtin = reading.__globals__, reading.__builtins__
        if not (kind(home) is kind(builtin) is record and keep(home) and keep(builtin) and keep(system) and keep(tools)
                and keep(rules)) or 'modules' not in system:
            return never
        registered = system['modules']
        if kind(registered) is not record or not keep(registered) or package_name not in registered:
            return never
        package = registered[package_name]
        if kind(package) is not module or not keep(package.__dict__):
            return never
        owners = [registered.get(package_name+'.'+name) for name in names]
        if not every(each(is_, each(kind, owners), repeat(module))) or not every(
                each(is_, owners, [package.__dict__.get(name) for name in names])):
            return never
        spaces = [owner.__dict__ for owner in owners]
        if not every([keep(space) for space in spaces]):
            return never
        spaces.append(home)
        classes = [spaces[place].get(name) for place, name in class_places]
        if not every(each(is_, each(kind, classes), repeat(kind))):
            return never
        functions, wrapped, properties, python = [home.get(name) for name in own], [], [], []
        for space in (rules, *spaces[:5]):
            functions.extend([value for value in held[number(space)][3] if kind(value) is function])
        for cls in classes:
            space = namespace_of(cls)
            if not keep(space):
                return never
            for name, value in space.items():
                if kind(value) is function:
                    functions.append(value)
                elif kind(value) is static or kind(value) is class_wide:
                    wrapped.append(value)
                elif kind(value) is managed:
                    properties.append(value)
                if name in ('__annotate_func__', '__annotations_cache__', '__slotnames__'):
                    python.append((cls, name, value))
        functions.extend(each(inner, wrapped))
        for accessor in accessors:
            functions.extend([value for value in each(accessor, properties) if value is not None])
        if not every(each(is_, each(kind, functions), repeat(function))):
            return never
        for value in functions:
            keywords, asked = value.__kwdefaults__, value.__code__.co_names
            if kind(asked) is not row or not every(each(is_, each(kind, asked), repeat(text))):
                return never                                    # names that could answer differently next time
            if not keep(value.__globals__) or keywords is not None and (kind(keywords) is not record or not keep(keywords)):
                return never
        # what may be set again on the same object
        columns = [(field, functions) for field in fields]
        columns += [(inner, wrapped), *[(accessor, properties) for accessor in accessors]]
        columns += [(kind, [package, *owners]), (kind, classes)]
        columns = row([(field, row(items), row(each(field, items))) for field, items in columns])
        python = row([(*entry, added_by_python(*entry)) for entry in python])
        rows = row(held.values())

        def unchanged():
            for space, count, keys, values in rows:
                if size(space) != count or not every(each(is_, space, keys)) or not every(each(is_, space.values(), values)):
                    return False
            for field, items, values in columns:
                if not every(each(is_, each(field, items), values)):
                    return False
            for cls, name, value, answer in python:             # decided by the contents of the entry
                if added_by_python(cls, name, value) is not answer:
                    return False
            return True
        return unchanged
    return watch


watch = _make()
