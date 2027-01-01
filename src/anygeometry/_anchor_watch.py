"""A shortcut before the anchor guard of the boundary sampling: whether nothing at all it reads has changed.

``prepared_material_curvilinear._sampling_anchor_context`` pins several modules, their functions and some classes at
every step of a sampling. ``look_for`` makes, for that reading, a function ``look``. ``look()`` returns a function
telling whether nothing the reading depends on has changed since. If so, the reading would find what it found before.
The answer False means nothing: the guard then reads and compares as always, so it refuses what it always refused and
nothing else.

Why True is enough. The reading runs only its own code, that of the rules in ``_class_metadata`` and native functions
of Python: all of them are compared with the originals, those of the import of the package. It never runs what it
finds; it asks for exact types, names, identities and the parts of functions, properties and code objects. So its
result, and whether it refuses, depends on
- which module, namespace and class stand under the names it asks for, and of what type they are;
- the names in those namespaces, their order, and which object stands under each;
- the types of these objects and of their types, and the parts of the functions and descriptors among them;
- a list of names Python itself keeps on a class, and whether another record of Python's there is empty.
All of that is held or asked again here. Objects are compared by ``id``: those the reading returns are alive as long
as its first result is, so their ``id`` cannot belong to another object. Any other object matters only by not being a
function of its module, which is asked again. So nothing is kept alive that the reading does not keep itself.
Python lets no dictionary, tuple, string, list, function or descriptor become an object of another type, so their
types are asked for once; those of modules, classes and members are asked for again.

It is meant for the ordinary state of the package. In any other, the answer is always False. No code of a caller can
run here: names are used only when all of a namespace are exact strings, types and identities are read natively, and
these functions ask no namespace for a name of their own (all they use are variables of ``_make``). They keep no
module and no namespace either: the planner's record of its processes counts what a function holds and refuses such
state. Python's own import machinery behind ``__import__`` is taken as given.
"""


def _make():
    import builtins
    from importlib.machinery import ModuleSpec
    from itertools import compress, repeat
    from operator import attrgetter, is_
    import sys
    from . import _class_metadata as metadata

    kind, every, some, each, size, row, number, chosen = type, all, any, map, len, tuple, id, compress
    record, text, static, class_wide, managed, series = dict, str, staticmethod, classmethod, property, list
    function, module, plain = type(_make), type(sys), object
    namespace_of, bases_of, view = type.__dict__['__dict__'].__get__, type.__dict__['__mro__'].__get__, type(type.__dict__)
    importer, system_function = builtins.__import__, sys.getrecursionlimit      # the module ``sys`` is its ``__self__``
    code_type, spec_type, contents = type(_make.__code__), ModuleSpec, ModuleSpec.__dict__['__dict__'].__get__
    parts = attrgetter('__code__', '__defaults__', '__kwdefaults__', '__closure__')
    package_name = __package__
    names = ('nurbs_domain', 'nurbs_section_faces', 'branch_predicates', 'support_curves', 'surface_capabilities',
             'material_arrangement', 'section_chart', 'trimmed_charts')
    # as in the reading: the place of the module and the name of the class; 8 is the reading's own module
    class_places = ((5, 'MaterialDomain'), (1, '_Chart'), (2, '_Arc'), (8, 'PlaneNurbsCurve'), (6, 'SectionChart'),
                    (4, 'SurfaceCapabilities'), (4, 'JacobianBounds'), (7, 'TrimmedSurfaceChart'))
    own = ('_sampling_anchor_arithmetic', '_sampling_anchor_eligible', '_sampling_anchor_context')
    fields, home_of = tuple(map(attrgetter, ('__code__', '__defaults__', '__kwdefaults__'))), attrgetter('__globals__')
    accessors = tuple(map(attrgetter, ('fget', 'fset', 'fdel')))
    inner = attrgetter('__func__')

    def asked_by(code):
        found = set(code.co_names)
        for constant in code.co_consts:
            if type(constant) is code_type:
                found |= asked_by(constant)
        return found
    rules_now = metadata.__dict__
    rule_functions = tuple([(name, *parts(value)) for name, value in rules_now.items() if type(value) is function])
    rule_names = tuple(sorted(set().union(*(asked_by(code) for _, code, *_ in rule_functions))))
    rule_values = tuple([(name, rules_now[name]) for name in rule_names if name in rules_now and type(rules_now[name]) not in (function, module)])

    def never():
        return False

    def look_for(reading):
        """``look()`` for this very function as it is now, with the native functions it uses."""
        code, rest = reading.__code__, parts(reading)[1:]
        known = reading.__builtins__
        native, native_rules = (tuple([(name, known[name]) for name in sorted(asked)
                                       if name in known and not name.startswith('__')]) for asked in (asked_by(code), rule_names))
        reading_name = reading.__name__
        if rest != (None,)*3 or type(importer) is not type(len):
            return lambda: never

        def look():
            kept, functions = {}, []

            def keep(space):
                """Hold the names of a namespace and what stands under them; whether it is an ordinary one."""
                if number(space) in kept:
                    return True
                if kind(space) is not record and kind(space) is not view:
                    return False
                keys = row(space)
                if not every(each(is_, each(kind, keys), repeat(text))):
                    return False
                kept[number(space)] = space, size(keys), keys, row(each(number, space.values()))
                return True
            builtin_module, system = importer.__self__, system_function.__self__
            if kind(system) is not module or kind(builtin_module) is not module or not keep(system.__dict__):
                return never
            builtin_names = builtin_module.__dict__
            if not keep(builtin_names):
                return never
            registry = system.__dict__.get('modules')
            if kind(registry) is not record or not keep(registry):
                return never
            prepared = registry.get(package_name+'.prepared_material_curvilinear')
            if kind(prepared) is not module or not keep(prepared.__dict__):
                return never
            home = prepared.__dict__
            # the code that will run is the original one
            read, entries = home.get(reading_name), home.get('class_entries')
            if (kind(read) is not function or kind(entries) is not function or read.__globals__ is not home
                    or read.__builtins__ is not builtin_names):
                return never
            if read.__code__ is not code or not every(each(is_, parts(read)[1:], rest)):
                return never
            rules = entries.__globals__
            if not keep(rules) or rules.get('class_entries') is not entries or entries.__builtins__ is not builtin_names:
                return never
            for name, *original in rule_functions:
                value = rules.get(name)
                if kind(value) is not function or value.__globals__ is not rules or not every(each(is_, parts(value), original)):
                    return never
                functions.append(value)
            if not every([rules.get(name) is value for name, value in rule_values]) or not every(
                    [builtin_names.get(name) is value and name not in home for name, value in native]) or not every(
                    [builtin_names.get(name) is value and name not in rules for name, value in native_rules]):
                return never
            # the import statements of the reading find these modules, by way of this package
            tools, typing_module = registry.get('types'), registry.get('typing')
            if (builtin_names.get('__import__') is not importer or registry.get('sys') is not system
                    or kind(tools) is not module or kind(typing_module) is not module or rules.get('types') is not tools
                    or rules.get('typing') is not typing_module or not keep(tools.__dict__)
                    or tools.__dict__.get('FunctionType') is not function or tools.__dict__.get('ModuleType') is not module):
                return never
            package, spec, spec_space = registry.get(package_name), home.get('__spec__'), namespace_of(spec_type)
            if (kind(package) is not module or not keep(package.__dict__) or kind(home.get('__package__')) is not text
                    or home['__package__'] != package_name or kind(spec) is not spec_type or not keep(spec_space)
                    or '__getattribute__' in spec_space or not keep(contents(spec))):
                return never
            owners = [registry.get(package_name+'.'+name) for name in names]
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
            functions.extend([home.get(name) for name in own])
            seen, wrapped, properties, members, caches, lists = [], [], [], [], [], []
            for space in spaces[:5]:                            # which of them are functions of this module is asked again
                which = row(each(is_, each(kind, space.values()), repeat(function)))
                found = row(chosen(space.values(), which))
                functions.extend([value for value in found if home_of(value) is space])
                seen.append((space, which, row(each(number, each(home_of, found)))))
            for cls in classes:
                space, bases = namespace_of(cls), bases_of(cls)
                if not keep(space) or size(bases) != 2 or bases[1] is not plain:
                    return never
                members.extend(space.values())
                functions.extend([value for value in space.values() if kind(value) is function])
                wrapped.extend([value for value in space.values() if kind(value) is static or kind(value) is class_wide])
                properties.extend([value for value in space.values() if kind(value) is managed])
                cache, producer, slots = space.get('__annotations_cache__'), space.get('__annotate_func__'), space.get('__slots__', ())
                if kind(cache) is record:
                    caches.append((cache, size(cache) == 0))
                    if size(cache) and kind(producer) is function and home_of(producer) is typing_module.__dict__:
                        return never                            # decided by what the producer holds
                if '__slotnames__' in space:                    # what ``copyreg`` keeps there when an object is copied
                    listed = space['__slotnames__']
                    if (kind(listed) is not series or kind(slots) is not row or not every(each(is_, each(kind, slots), repeat(text)))
                            or not every(each(is_, each(kind, listed), repeat(text)))
                            or some([name.startswith('__') for name in slots])):
                        return never
                    lists.append(listed)
            # the reading compares the types of the members: natively, where the type of each type is ``type``
            types_of = row(each(kind, members))
            if not every(each(is_, each(kind, types_of), repeat(kind))):
                return never
            functions.extend(each(inner, wrapped))
            for accessor in accessors:
                functions.extend([value for value in each(accessor, properties) if value is not None])
            if not every(each(is_, each(kind, functions), repeat(function))):
                return never
            for value in functions:
                keywords, asked = value.__kwdefaults__, value.__code__.co_names
                if kind(asked) is not row or not every(each(is_, each(kind, asked), repeat(text))):
                    return never                                # names that could answer differently next time
                if not keep(value.__globals__) or keywords is not None and (kind(keywords) is not record or not keep(keywords)):
                    return never
            # what may be set again on the same object
            columns = [(field, functions) for field in fields]
            columns += [(inner, wrapped), *[(accessor, properties) for accessor in accessors], (bases_of, classes)]
            columns = row([(field, row(items), row(each(field, items))) for field, items in columns])
            typed = [builtin_module, system, tools, typing_module, package, spec, prepared, *owners, *classes, *members, *types_of]
            typed, types_now = row(typed), row(each(kind, typed))
            rows, seen, caches = row(kept.values()), row(seen), row(caches)
            lists = row([(listed, row(listed)) for listed in lists])

            def unchanged():
                for space, count, keys, values in rows:
                    if size(space) != count or not every(each(is_, space, keys)) or row(each(number, space.values())) != values:
                        return False
                for space, which, homes in seen:
                    if (row(each(is_, each(kind, space.values()), repeat(function))) != which
                            or row(each(number, each(home_of, chosen(space.values(), which)))) != homes):
                        return False
                for field, items, values in columns:
                    if not every(each(is_, each(field, items), values)):
                        return False
                for listed, before in lists:
                    if size(listed) != size(before) or not every(each(is_, listed, before)):
                        return False
                for cache, was_empty in caches:
                    if (size(cache) == 0) is not was_empty:
                        return False
                return every(each(is_, each(kind, typed), types_now))
            return unchanged
        return look
    return look_for


look_for = _make()
