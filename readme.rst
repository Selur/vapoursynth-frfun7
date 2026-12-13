Description
===========

Frfun7 is a spatial fractal denoising plugin by Copyright (C) 2002-2006, 2013 Marc Fauconneau (prunedtree), (C)2021 Ferenc Pintér.

One library serves VapourSynth (API 4, R55 or newer) and AviSynth+ (3.6 or
newer). SSE2, SSE4.1, AVX, AVX2 (x86) and NEON (arm64) code paths are picked
at runtime; every path gives the same output as the C code.


Usage
=====
::

    frfun7.Frfun7(clip clip[, float l=1.1, float t=6.0, float tuv=2.0, int p=0, int tp1=0, int r1=3, int opt=-1])


Parameters:
    *clip*
        A clip to process. It must be 8 bit Gray or YUV.

        Clips with a variable format are accepted, each frame is then
        checked individually.

        Every processed plane must be at least (2 * r1 + 8) x (2 * r1 + 4)
        pixels.

    *l*
        It should be called "lambda" but that word is reserved by Python.

        Adjusts the power of the local denoising.
        
        It must not be negative.

        Default: 1.1.

    *t*
        Limits the maximum luma denoising power for edges.

        0 disables processing of the luma plane.

        It must not be negative.

        Default: 6.0.

    *tuv*
        Limits the maximum chroma denoising power for edges.

        0 disables processing of the chroma planes.

        It must not be negative.

        Default: 2.0.

    *p*
        Selects the type of filtering.

        0 - the basic algorithm

        1 - adaptive overlapping

        2 - temporal

        4 - adaptive radius

        Default: 0.

    *tp1*
        A threshold which affects p=1. Values greater than 0 will make it skip processing some pixels.

        Default: 0.

    *r1*
        Radius for first pass of the internal algorithm.

        It can be 2 or 3. 2 is faster.

        Default: 3.

    *opt*
        Selects the instruction set. An error is raised if the CPU or the
        build lacks the one requested.

        -1 - best available

        0 - C

        1 - SSE2

        2 - SSE4.1

        3 - AVX

        4 - AVX2

        5 - NEON

        All produce identical output.

        Default: -1.


AviSynth+
=========
::

    frfun7(clip clip[, float lambda=1.1, float T=6.0, float Tuv=2.0, int P=0, int TP1=0, int R1=3, int opt=-1])

The argument list is that of the AviSynth frfun7 plugin, plus *opt*, so
existing scripts keep working. *lambda*, *T*, *Tuv*, *P*, *TP1* and *R1* are
the VapourSynth parameters *l*, *t*, *tuv*, *p*, *tp1* and *r1*.

Input: 8 bit Y and planar YUV, with or without alpha; the alpha plane is
copied.

The output is identical to the VapourSynth interface for the same input.
The filter is ``MT_NICE_FILTER``.


Installation
============

Prebuilt wheels for Windows x64, Linux x86_64 and macOS arm64 are
attached to each `GitHub release
<https://github.com/Selur/vapoursynth-frfun7/releases>`_. The wheel installs
the plugin into the VapourSynth plugin folder of the Python package, so it
is autoloaded::

    pip install vapoursynth_frfun7-*.whl

For other VapourSynth installs (installer, system package) and for
AviSynth+, copy the library from the ``Frfun7-<version>-<platform>.zip``
archive of the release into the plugin folder (or load it with
``LoadPlugin``).


Testing
=======

``test/test_frfun7.py`` runs the plugin on synthetic clips: it checks
that every instruction set this CPU offers produces the same output as
the C code in every mode, that the planes are denoised, that
``t=0``/``tuv=0`` leave the respective planes untouched and that
unsupported formats and parameters are rejected. It needs the
``vapoursynth`` Python module and ``numpy``::

    python3 test/test_frfun7.py build/libfrfun7.so

``build/kernel_test`` (also run by ``meson test``) compares every
instruction set this CPU offers with the C code on synthetic planes
without a host; ``kernel_test --bench`` times them.


Compilation
===========

Meson and Ninja are required. The VapourSynth API 4 headers
(``include/vapoursynth``) and the AviSynth+ headers
(``include/avisynth``) are bundled, a system installation of VapourSynth
is optional.

::

    meson setup build
    ninja -C build

Each instruction set is compiled in its own file with its own compiler
flags, the rest of the library needs no more than the baseline of the
platform.

On Windows, ``build.bat`` builds ``build\frfun7.dll`` with clang-cl or
MSVC and a static runtime.

On macOS the plugin is built as ``libfrfun7.dylib``, which is the only
extension VapourSynth autoloads there.


License
=======

GPLv2.
