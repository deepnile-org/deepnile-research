# Working on DeepNile

DeepNile is built in the open: what you see here is our working code, published as we go, unfinished parts
included. Questions, bug reports and pull requests are welcome.

## How this repository is kept

We work in one source tree, and every DeepNile repository is a copy of its part of that tree. Each sync brings the
tree's current state here as a new commit. So a pull request is not merged with GitHub's button: when we accept one,
we apply it in the tree and it comes back here with the next sync, with you named in that commit
(`Co-authored-by`). We then close the pull request with a link to that commit.

## Before you write code

- **A change to the protocol starts with its specification.** The specifications are in
  [deepnile-specs](https://github.com/deepnile-org/deepnile-specs). Each one lists the states, the messages, every
  failure case and the invariants that must always hold. A change that alters behaviour changes the spec first, then
  the code, then its tests. Open an issue first if you are unsure; it saves you work.
- **Every change comes with its test**, and the existing tests still pass. A check that depends on timing counts only
  after ten passes in a row.
- **Plain English** in comments and documents: say what the code does and why, without slogans.

## The agreement

Before your first pull request in a repository is accepted, you sign the [Contributor Licence Agreement](CLA.md)
by writing the line the CLA bot asks for in the pull request. You keep your copyright; the Company (MT THEMES LTD)
gets a licence to use your work in DeepNile, including a patent licence. It is the Apache Software Foundation's
model, in our own words.

## Security problems

Not in a public issue: see [SECURITY.md](SECURITY.md).

## The name and the mark

The code is under the Apache License 2.0. The name DeepNile and its mark are not part of that licence: a fork or a
separate network is welcome under another name.
