using Documenter, BandHartreeFock
using BandHartreeFock.Utils
using BandHartreeFock.HartreeFock
using BandHartreeFock.Plotting

makedocs(
    sitename="BandHartreeFock Documentation",
    pages=[
        "Overview" => "index.md",
        "Orbital interactions and cost" => "interactions.md",
        "API" => [
            "Core" => "core.md",
            "Utils" => "utils.md",
            "Plotting" => "plotting.md",
            "Hartree Fock" => "hartree-fock.md"
        ]
    ]
)
