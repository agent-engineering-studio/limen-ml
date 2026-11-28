# Security

If you find a vulnerability, do not open a public issue: use the private
report of the repository ("Report a vulnerability" in the Security tab), with
the version, the steps to reproduce it and what it allows. You will get an
answer within 7 days.

What the project handles, to judge a report: no network, no personal data, no
accounts. It trains on the arrays you pass. **Loading a model is running
code:** a pickled calibrator or explainer, and an ONNX file read by
onnxruntime, must come from a source you trust, such as your own training run.
