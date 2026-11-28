# Run before linking BrianVision.mll. A Maya that has the plugin loaded (or is stuck) keeps the
# file locked, so the linker can't overwrite it; a debugger (VS Code's) keeps the .pdb (debug
# symbols) locked the same way. Windows does allow renaming a file in use, so move the old ones
# aside, and clean up older moved-aside copies that are no longer in use.
#   cmake -DMLL=<path to BrianVision.mll> -P MoveAsideLoadedPlugin.cmake

string(REGEX REPLACE "\\.mll$" ".pdb" PDB "${MLL}")
string(TIMESTAMP stamp "%Y%m%d-%H%M%S")

foreach(file "${MLL}" "${PDB}")
    file(GLOB old_copies "${file}.old-*")
    foreach(old ${old_copies})
        file(REMOVE "${old}") # fails quietly while that copy is still in use somewhere
    endforeach()

    if(EXISTS "${file}")
        file(RENAME "${file}" "${file}.old-${stamp}" RESULT result)
        if(NOT result EQUAL 0)
            message(WARNING "Couldn't move ${file} aside: ${result}")
        endif()
    endif()
endforeach()
