project('frfun7', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17', 'warning_level=2'],
  meson_version : '>=0.64.0',
  version : '1.2.0'
)

sources = [
  'source/Core.cpp',
  'source/cpu.cpp',
  'source/AVSPlugin.cpp',
  'source/VSPlugin.cpp'
]

# One library for both hosts: VapourSynth (VapourSynthPluginInit2) and AviSynth+ (AvisynthPluginInit3, vendored 3.7.5 headers).
avisynth_inc = include_directories('include/avisynth', is_system : true)

# Prefer system VapourSynth headers, fall back to the vendored API 4 headers.
system_vs_dep = dependency('vapoursynth', version : '>=55', required : false)
if system_vs_dep.found()
  vapoursynth_dep = system_vs_dep.partial_dependency(compile_args : true, includes : true)
else
  vapoursynth_dep = declare_dependency(include_directories : include_directories('include/vapoursynth', is_system : true))
endif

cxx = meson.get_compiler('cpp')
msvc = cxx.get_argument_syntax() == 'msvc'
clang_cl = cxx.get_id() == 'clang-cl'

cflags = cxx.get_supported_arguments(['-Wshadow'])
ldflags = []

cpu = host_machine.cpu_family()
host_system = host_machine.system()

if cpu.startswith('x86') and not msvc
  add_project_arguments('-mfpmath=sse', '-msse2', language : 'cpp')
  if (host_system == 'windows' or host_system == 'cygwin') and cpu == 'x86'
    cflags += '-mstackrealign'
    ldflags += '-Wl,--kill-at'
  endif
endif

# SIMD kernels, each in its own library with its own instruction set flags; selected at runtime (cpu.cpp).
simd_libs = []
simd_args = []
if cpu == 'x86_64' or cpu == 'x86'
  simd_args += '-DFRFUN7_X86'
  simd = {
    'sse2' : {'msvc' : [], 'gcc' : ['-msse2']},
    'sse41' : {'msvc' : [], 'gcc' : ['-msse4.1']},
    'avx' : {'msvc' : ['/arch:AVX'], 'gcc' : ['-mavx']},
    'avx2' : {'msvc' : ['/arch:AVX2'], 'gcc' : ['-mavx2']},
  }
  foreach name, s : simd
    simd_libs += static_library('kernels_' + name, 'source/kernels_' + name + '.cpp',
      cpp_args : cflags + simd_args + ((msvc and not clang_cl) ? s['msvc'] : s['gcc']),
      gnu_symbol_visibility : 'hidden',
      pic : true
    )
  endforeach
elif cpu == 'aarch64'
  simd_args += '-DFRFUN7_NEON'
  sources += 'source/kernels_neon.cpp'
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_system == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  libdir = join_paths(get_option('prefix'), get_option('libdir'))
  if system_vs_dep.found()
    libdir = system_vs_dep.get_variable(pkgconfig : 'libdir', default_value : libdir)
  endif
  install_dir = join_paths(libdir, 'vapoursynth')
endif

shared_module('frfun7', sources,
  cpp_args : cflags + simd_args,
  dependencies : vapoursynth_dep,
  include_directories : avisynth_inc,
  link_args : ldflags,
  link_with : simd_libs,
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Every SIMD tier against the C++ kernels on synthetic planes (meson test; kernel_test --bench also times them); not part of wheel builds.
if not get_option('python_package')
  kernel_sources = ['test/kernel_test.cpp', 'source/Core.cpp', 'source/cpu.cpp']
  if cpu == 'aarch64'
    kernel_sources += 'source/kernels_neon.cpp'
  endif
  kernel_test = executable('kernel_test', kernel_sources,
    cpp_args : cflags + simd_args,
    link_with : simd_libs,
    install : false
  )
  test('kernels', kernel_test, timeout : 300)
endif
