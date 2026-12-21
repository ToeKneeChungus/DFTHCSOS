"""dfthcopt: optimizer infrastructure for the DFTHC-SOS competition.

Modules:
  paths      project paths; imports the verifier with a kickmix stub off Linux
  refcache   cached FCIDUMP reference; verifier-identical SubmissionInputs
  encode     Givens trees, angle words, decoded X and h'
  costs      exact reference-QROM Toffoli/qubit model and score resources
  proxy      local proxy score (verifier metrics + modeled resources)
  runlog     runs/log.jsonl and leaderboard
  official   the kickmix verifier, native or in Docker

Theory: docs/theory.md.
"""
