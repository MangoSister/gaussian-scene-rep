# Configure and build GSR (Release). Run from the repository root, for example:
#   .\build.ps1 -vcpkg_dir <path to vcpkg> -optix_dir "<path to OptiX SDK 9.1.0>"
# vcpkg installs the C++ dependencies listed in vcpkg.json; CMake downloads Slang (cmake/gsr_core.cmake).
param(
    [Parameter(Mandatory)] [string]$vcpkg_dir,
    [Parameter(Mandatory)] [string]$optix_dir,
    [bool]$clean = $false,
    [bool]$build_binary = $true
)

Write-Host "vcpkg directory: $vcpkg_dir" -ForegroundColor Cyan
Write-Host "OptiX directory: $optix_dir" -ForegroundColor Cyan

$vcpkg_toolchain_file = Join-Path -Path $vcpkg_dir -ChildPath "scripts/buildsystems/vcpkg.cmake"

# Third-party sources under src/ks/deps.
git submodule update --init
if ($LASTEXITCODE -ne 0) { throw "git submodule update failed" }

New-Item -ItemType Directory -Force .\build | Out-Null
if ($clean) {
    Write-Host "Cleaning build folder..." -ForegroundColor Green
    Get-ChildItem -Path .\build | Remove-Item -Recurse -Force
}

# Beware of spaces in the paths.
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_TOOLCHAIN_FILE=$vcpkg_toolchain_file" "-DOptiX_INSTALL_DIR=$optix_dir"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
if ($build_binary) {
    cmake --build build --config Release --parallel
    if ($LASTEXITCODE -ne 0) { throw "Build failed" }
    Write-Host "Done: build\bin\Release\gsr.exe" -ForegroundColor Green
}
else {
    Write-Host "Done: open build\gsr.sln to build." -ForegroundColor Green
}
