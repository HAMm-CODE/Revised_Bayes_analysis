# Analysis code

The central thesis question is “How much can one number a day tell us about
what happens inside the forest, and how sure can we be?” Focus on what
daily NEE constrains about DALEC2 parameters, carbon pools and fluxes, and
how much uncertainty remains. Keep exploration limited to checks that
inform a thesis decision, support a reported result or verify correctness.

Keep analysis code as simple and readable as possible. Use short, direct
notebook cells with clear variable names. Avoid unnecessary functions,
classes, abstractions, and dependencies. Keep each step easy for the user
to inspect and change. Let the user guide the analysis decisions.

Follow the user's existing FI-Hyy DALEC2 thesis methods as a guide. Explain
the purpose of each step and how to interpret the result before moving on.
Check earlier choices against the data and flag differences for discussion.
Flag weak evidence explicitly, including in earlier choices. Distinguish
site measurements, indirect estimates and unsupported assumptions. Where
site evidence is weak or absent, prefer published DALEC2 ranges if the
equations and units match. Explain any choice of prior shape or spread.
Leave notebook execution to the user unless asked to run it.

Plan for transfer to CSC Roihu. Use relative data paths, keep dependencies
in requirements.txt, and recreate the environment on the target system.
