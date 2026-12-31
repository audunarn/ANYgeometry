"""A shortcut before the anchor guard of the boundary sampling: whether nothing at all it reads has changed.

``prepared_material_curvilinear._sampling_anchor_context`` pins several modules, their functions and some classes at
every step of a sampling. ``watch`` takes hold of every namespace that reading asks for a name, whole and in its order,
and of every function, descriptor and keyword dictionary it opens. The function it returns tells whether they all are
the very same objects still. Then the reading would find what it found before. The answer False means nothing: the
guard then reads and compares as always, so it refuses what it always refused and nothing else.

It is meant for the ordinary state of the package only. Where names are not exact strings, where Python's import, its
modules ``sys`` and ``types`` or the package are not the ones of the start, where the rules of ``_class_metadata`` are
replaced or depend on more than the class, or where a comparison of the reading could run code of a caller, the answer
is always False. So no code of a caller can run here: only identities are compared, no name is hashed that is not an
exact string, and these two functions ask no namespace for a name of their own (all they use are variables of
``_make``). Python's own import machinery behind ``__import__`` is taken as given.

``_make`` keeps no module and no namespace: the planner's record of its processes counts what a function holds, and
refuses such state. They are taken from the reading, each time.
"""


def _make():
    import builtins
    from importlib.machinery import ModuleSpec
    from itertools import repeat
    from operator import attrgetter, is_
    import sys
    from . import _class_metadata as metadata

    kind, every, each, size, row, number = type, all, map, len, tuple, id
    record, text, static, class_wide, managed = dict, str, staticmethod, classmethod, property
    function, module, native = type(_make), type(sys), type(len)
    namespace_of, view = type.__dict__['__dict__'].__get__, type(type.__dict__)
    importer, system_function = builtins.__import__, sys.getrecursionlimit      # the module ``sys`` is its ``__self__``
    rule_fields = attrgetter('__code__', '__defaults__', '__kwdefaults__')
    rule_functions = tuple([(name, value, *rule_fields(value)) for name, value in metadata.__dict__.items()
                            if type(value) is function])
    package_name = __package__
    names = ('nurbs_domain', 'nurbs_section_faces', 'branch_predicates', 'support_curves', 'surface_capabilities',
             'material_arrangement', 'section_chart', 'trimmed_charts')
    # as in the reading: the place of the module and the name of the class; 8 is the reading's own module
    class_places = ((5, 'MaterialDomain'), (1, '_Chart'), (2, '_Arc'), (8, 'PlaneNurbsCurve'), (6, 'SectionChart'),
                    (4, 'SurfaceCapabilities'), (4, 'JacobianBounds'), (7, 'TrimmedSurfaceChart'))
    own = ('_sampling_anchor_arithmetic', '_sampling_anchor_eligible', '_sampling_anchor_context')
    fields = tuple(map(attrgetter, ('__code__', '__defaults__', '__kwdefaults__')))
    accessors = tuple(map(attrgetter, ('fget', 'fset', 'fdel')))
    inner = attrgetter('__func__')

    def never():
        return False

    def watch(reading):
        """A function telling whether nothing ``reading``, the anchor context, reads has changed since now."""
        held = {}

        def keep(space):
            """Hold a namespace; whether it is an ordinary one and all its names are exact strings."""
            if kind(space) is not record and kind(space) is not view:
                return False
            if number(space) not in held:
                held[number(space)] = space, size(space), row(space), row(space.values())
            return every(each(is_, each(kind, held[number(space)][2]), repeat(text)))
        if kind(reading) is not function or kind(importer) is not native:
            return never
        home, builtin_names, system = reading.__globals__, reading.__builtins__, system_function.__self__
        if kind(system) is not module or not keep(home) or not keep(builtin_names) or not keep(system.__dict__):
            return never
        registry, entries = system.__dict__.get('modules'), home.get('class_entries')
        if kind(registry) is not record or not keep(registry) or kind(entries) is not function:
            return never
        rules, tools = entries.__globals__, registry.get('types')
        if (not keep(rules) or rules.get('types') is not tools or kind(tools) is not module
                or not keep(tools.__dict__) or kind(rules.get('typing')) is not module):
            return never
        typing_names = rules['typing'].__dict__
        # the import statements of the reading find the modules of the start, by way of this package
        if (builtin_names.get('__import__') is not importer or registry.get('sys') is not system
                or tools.__dict__.get('FunctionType') is not function or tools.__dict__.get('ModuleType') is not module):
            return never
        package, spec = registry.get(package_name), home.get('__spec__')
        if (kind(package) is not module or not keep(package.__dict__) or kind(home.get('__package__')) is not text
                or home['__package__'] != package_name or kind(spec) is not ModuleSpec or not keep(spec.__dict__)):
            return never
        owners = [registry.get(package_name+'.'+name) for name in names]
        if not every(each(is_, each(kind, owners), repeat(module))) or not every(
                each(is_, owners, [package.__dict__.get(name) for name in names])):
            return never
        # the rules for the entries Python itself adds to a class: the ones of the start, so their answers are known
        for name, value, *parts in rule_functions:
            if (rules.get(name) is not value or value.__globals__ is not rules
                    or not every(each(is_, rule_fields(value), parts))):
                return never
        spaces = [owner.__dict__ for owner in owners]
        if not every([keep(space) for space in spaces]):
            return never
        spaces.append(home)
        classes = [spaces[place].get(name) for place, name in class_places]
        if not every(each(is_, each(kind, classes), repeat(kind))):
            return never
        functions, wrapped, properties, empty = [home.get(name) for name in own], [], [], []
        functions.extend([value for name, value, *parts in rule_functions])
        for space in spaces[:5]:
            functions.extend([value for value in held[number(space)][3] if kind(value) is function])
        for cls in classes:
            space = namespace_of(cls)
            if not keep(space) or '__slotnames__' in space:
                return never
            for value in space.values():
                if kind(value) is function:
                    functions.append(value)
                elif kind(value) is static or kind(value) is class_wide:
                    wrapped.append(value)
                elif kind(value) is managed:
                    properties.append(value)
                elif kind(kind(value)) is not kind:             # the reading compares this type: with its own code
                    return never
            cache, producer = space.get('__annotations_cache__'), space.get('__annotate_func__')
            if kind(cache) is record:
                if size(cache) == 0:
                    empty.append(cache)
                elif kind(producer) is function and producer.__globals__ is typing_names:
                    return never                                # decided by what the producer holds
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
        columns += [(kind, [tools, package, spec, *owners]), (kind, classes)]
        columns = row([(field, row(items), row(each(field, items))) for field, items in columns])
        rows, empty = row(held.values()), row(empty)

        def unchanged():
            for space, count, keys, values in rows:
                if size(space) != count or not every(each(is_, space, keys)) or not every(each(is_, space.values(), values)):
                    return False
            for field, items, values in columns:
                if not every(each(is_, each(field, items), values)):
                    return False
            return not any_of(empty)
        return unchanged
    any_of = any
    return watch


watch = _make()
