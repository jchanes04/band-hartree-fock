# BandHartreeFock

## Setup and Documentation

To get started with the project, clone this Git repository to your local development environment. Open the project root directory and run `julia --project=.` to start the Julia CLI with the current project environment. Enter the package manager by pressing `]` and then run `instantiate`. This will install all necessary dependencies for the project. Press backspace to exit the package manager and verify that `using BandHartreeFock` succeeds with no errors.

Most of the information regarding how to use this library is contained in the documentation. The documentation is generated from the docstrings written in the package codebase, and the build step is run in its own isolated environment inside of `docs/`. From your terminal, use `cd docs` to change to the documentation directory. Then run `julia --project=.` to enter the documentation environment. Again, enter the package manager with `]` and use `instantiate` to install the necessary documentation dependencies. After instantiating, use `develop ..` to make the `BandHartreeFock` package in the parent folder available to the documentation environment. Finally, run the following command to build the documentation: `julia --project=. make.jl`.

Once the documentation is built, you can open the HTML files directly or use a live server to explore them. The latter is recommended. The easiest way to run a live server is through the Live Server VSCode extension. Once the extension is installed, create a `.vscode` folder in the project root. Create a `settings.json` file with the following content:
```json
{
    "liveServer.settings.root": "/docs/build"
}
```

This will make the Live Server extension start from the correct folder. Finally, you can use the Command Palette or click the button in the bottom-right corner of your editor to start the live server and browse the documentation. 

## Examples

The [examples](examples/README.md) cover 1D and 2D charge-density waves,
Chern-insulator transitions driven by mass or interactions, and continuum spin
polarization. Each separates library usage from optional plots and validation,
with saved numerical results.
Run all examples with `julia --project=. examples/run_examples.jl`.

## TODO
- [ ] Implement order parameter helpers
- [ ] Implement better plots
    - [ ] 3D Bandplot
    - [ ] Phase diagram
    - [ ] Isolate specific bands
    - [ ] Coloring based on phase
- [ ] Documentation/interface files
- [ ] Logging/diagnostics
- [ ] Set up as proper package (no need for top-level include)
- [ ] ODA/DIIS/annealing/other algorithm improvements
- [ ] General cleanup/style
