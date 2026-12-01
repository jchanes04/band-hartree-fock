# Ordinary Julia I/O shared by the optional illustration modules.
# Include this file inside a module that imports Printf.
function write_artifacts(output_dir; title, parameters, columns, rows, checks, notes, figure,
    description_link="../README.md")
    mkpath(output_dir)
    csv(value) = occursin(r"[,\"\n]", string(value)) ?
        "\""*replace(string(value), "\""=>"\"\"")*"\"" : string(value)
    open(joinpath(output_dir, "summary.csv"), "w") do io
        println(io, join(csv.(columns), ','))
        for row in rows
            println(io, join(csv.(row), ','))
        end
    end
    display_value(value::Real) = @sprintf("%.9g", value)
    display_value(value) = replace(string(value), "|"=>"\\|")
    open(joinpath(output_dir, "summary.md"), "w") do io
        println(io, "# ", title, "\n")
        println(io, "Generated with Julia ", VERSION, ". ", parameters, "\n")
        println(io, "![", title, "](", figure, ")\n")
        println(io, "| ", join(columns, " | "), " |")
        println(io, "| ", join(fill("--:", length(columns)), " | "), " |")
        for row in rows
            println(io, "| ", join(display_value.(row), " | "), " |")
        end
        println(io)
        for (label, passed) in checks
            println(io, "- ", passed ? "PASS" : "FAIL", ": ", label)
        end
        for note in notes
            println(io, "\n", note)
        end
        println(io, "\nSee the [example description](", description_link, ") for conventions and reference equations.")
    end
    println(title, ": ", count(last, checks), "/", length(checks), " checks passed; results in ", output_dir)
end

function require_checks(checks)
    all(last, checks) || error("Example checks failed: "*
        join(first.(filter(check -> !last(check), checks)), ", "))
end
