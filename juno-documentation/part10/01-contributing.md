(ch-10-1)=
# 10.1. Contributing

This document covers the branching model, feature contribution workflow, and release process.

For roles, decision-making authority, and governance, see [Governance](#ch-10-2).

---

## Branching model

| Branch | Purpose |
|--------|---------|
| `main` | Stable, released code only. Never committed to directly. |
| `release-X.Y.Z` | Ongoing development for an upcoming release. All features target this branch. |
| `NNN-short-description` | Short-lived feature branch. Branched from and merged back into the active release branch. |

---

## Contributing a feature

### 1. Sync the active release branch

```bash
git checkout release-0.1.1
git fetch
git pull origin release-0.1.1
```

### 2. Create a feature branch

Branch names follow the pattern `NNN-short-description`, where `NNN` is the issue number from the [project tracker](https://github.com/orgs/ml-cab/projects/1/views/1).

```bash
git checkout -b 43-fix-windows-startup release-0.1.1
```

### 3. Implement and push

```bash
git add scripts/run.bat
git commit -m "#43 fix dots in offending blocks on Windows"
git push origin 43-fix-windows-startup
```

### 4. Open a merge request

Open an MR from `43-fix-windows-startup` into the active release branch (e.g. `release-0.1.1`) via the [branch comparison page](https://github.com/ml-cab/juno/compare): click the green `Create pull request` button after selecting branches.

- The feature must be reviewed by at least one maintainer.
- The feature branch is squash-merged (preserving the issue number) and then deleted.

---

## Release process

Releases are cut from the release branch into `main` by a maintainer.

### Step 1. Merge the release branch into `main`

Open an MR from `release-0.1.0` into `main` via the [branch comparison page](https://github.com/ml-cab/juno/compare). After review, merge and run a smoke test. 

### Step 2. Publish to Maven Central

```bash
mvn clean verify
mvn clean deploy -Prelease-sign,central-publish -DskipTests
```

### Step 3. Tag the release

```bash
git tag -a v0.1.0 -m "Juno-0.1.0"
git push origin --tags
```

### Step 4. Create a GitHub Release

Create a new Release in the Git UI, attaching the version tag and a description of changes. Release notes live in [Release notes](#ch-11-1).

### Step 5. Prepare the next release branch e.g. release-0.1.1

Bump the version in the same commit that creates the branch, before any feature work lands on it:

```bash
git checkout -b release-0.1.1 main
mvn versions:set -DnewVersion=0.1.1 -DgenerateBackupPoms=false   # every module and juno-bom
git commit -am "bump-up versions for release-0.1.1"
git push origin release-0.1.1
```

Do the same on the `release-0.1.1` branch of `juno-test-kit`: set its `<parent>` version to `0.1.1`.

```{important}
A release branch that still carries the previous version is a hazard: every local `mvn install` on it
overwrites the published artifacts of the last release in `~/.m2` with unreleased code, and anything
built against that version (the cookbook, an embedding application) silently picks the unreleased code
up on that machine while a clean machine gets the real release. Check after creating the branch:
`grep -m1 '<version>' pom.xml` must print the new version.
```

All subsequent feature branches target `release-0.1.1` from this point forward.

---

[<- 9.8 Disclaimer of Warranties](#ch-9-8) &nbsp;|&nbsp; [Table of Contents](../index.md) &nbsp;|&nbsp; [10.2 Governance ->](#ch-10-2)
