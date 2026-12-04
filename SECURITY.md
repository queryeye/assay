# Security policy

## Reporting a vulnerability

Please report vulnerabilities in Assay privately, through GitHub's private vulnerability reporting:
open the repository's **Security** tab and choose **Report a vulnerability**
(<https://github.com/queryeye/assay/security/advisories/new>). Do not open a public issue for a
vulnerability.

What counts as a vulnerability here: a way to make Assay execute code from an inspected file, read
or write outside the directories it was given, send data over the network other than what the README
describes, or crash or hang on a crafted file in a way that blocks an inspection.

A report is easier to act on when it includes the Assay version (`assay --version`), the command
line, and a description of the input. If the input is a file that is dangerous to open, describe how
to construct it rather than attaching it.

## What is not a vulnerability report

False positives and missed detections are welcome as ordinary Issues. One exception: if describing a
missed detection would hand out a working way to slip a harmful file past the checks, report it
privately as above.

Whether a particular published model is malicious is outside what this project judges; Assay reports
findings and reason codes, not verdicts about third-party distributions.

## Supported versions

Fixes are made on the latest release only.
