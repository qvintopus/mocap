#!/usr/bin/env bash
# Interactive updater. Checks every pinned item in manifest.yaml against upstream,
# shows what changed, updates only what you confirm, verifies, and commits+tags a snapshot.
#
#   scripts/update.sh                 interactive menu
#   scripts/update.sh --check         report only (exit 10 if updates exist)
#   scripts/update.sh --yes NAME...   update named items without prompts
#   scripts/update.sh --rollback TAG  restore manifest+locks from snapshot tag and reinstall
#   scripts/update.sh --list-snapshots
. "$(dirname "$0")/lib/common.sh"
set +o pipefail   # `cmd | head` patterns below; errors handled explicitly
cd "$ROOT"

CHECK=0 YES=() ROLLBACK=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --check) CHECK=1 ;;
    --yes) shift; while [[ $# -gt 0 && $1 != --* ]]; do YES+=("$1"); shift; done; continue ;;
    --rollback) ROLLBACK=$2; shift ;;
    --list-snapshots) git tag -l 'env-*' -n1 --sort=-creatordate; exit 0 ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) die "unknown arg $1" ;;
  esac; shift
done

STATE_FILES=(manifest.yaml locks reqs)

if [[ -n $ROLLBACK ]]; then
  git rev-parse -q --verify "refs/tags/$ROLLBACK" >/dev/null || die "no tag $ROLLBACK (see --list-snapshots)"
  c_info "rolling back ${STATE_FILES[*]} to $ROLLBACK"
  git checkout "$ROLLBACK" -- "${STATE_FILES[@]}"
  "$ROOT/scripts/install.sh" --yes
  git add -A "${STATE_FILES[@]}" && git commit -qm "rollback to $ROLLBACK" && c_ok "rolled back + committed"
  exit 0
fi

# ---------------------------------------------------------------- collect candidates
# row: id|type|current|latest|count|summary|risk
ROWS=()
gh_slug() { sed -E 's#https://github.com/##; s#\.git$##' <<< "$1"; }

latest_ref() { # repo track -> "sha label"
  local repo=$1 track=$2
  if [[ $track == tags ]]; then
    local tag
    tag=$(git ls-remote --tags --refs --sort=-v:refname "$repo" 'v*' | head -1 | awk '{print $2}' | sed 's#refs/tags/##')
    [[ -n $tag ]] && { echo "$(git ls-remote "$repo" "refs/tags/$tag^{}" "refs/tags/$tag" | head -1 | cut -f1) $tag"; return; }
  fi
  echo "$(git ls-remote "$repo" HEAD | cut -f1) HEAD"
}

compare() { # slug base head -> "count<TAB>title1; title2..."
  local slug=$1 base=$2 head=$3
  command -v gh >/dev/null && gh auth status >/dev/null 2>&1 || { printf '?\t(gh not authed: no changelog)'; return; }
  gh api "repos/$slug/compare/$base...$head" --jq '[.ahead_by, ([.commits[-8:][] | .commit.message | split("\n")[0]] | reverse | join("; "))] | @tsv' 2>/dev/null \
    || printf '?\t(compare unavailable)'
}

c_info "checking components"
while IFS=$'\t' read -r name kind repo ref track dest env ce; do
  read -r lsha label < <(latest_ref "$repo" "$track") || true
  [[ -z $lsha || $lsha == "$ref" ]] && { c_ok "$name up to date"; continue; }
  IFS=$'\t' read -r cnt summ < <(compare "$(gh_slug "$repo")" "$ref" "$lsha"; echo) || true
  risk=low; [[ $ce == 1 ]] && risk="med (rebuilds pixi env)"; [[ $name == ComfyUI ]] && risk="med (core)"
  ROWS+=("$name|component|${ref:0:10}|${lsha:0:10} $label|$cnt|$summ|$risk|$lsha")
done < <(mf components)

c_info "checking models"
while IFS=$'\t' read -r id repo rev; do
  l=$(curl -sf "https://huggingface.co/api/models/$repo" | python3 -c 'import json,sys;print(json.load(sys.stdin)["sha"])' 2>/dev/null) || continue
  [[ $l == "$rev" ]] && { c_ok "model $id up to date"; continue; }
  ROWS+=("model:$id|model|${rev:0:10}|${l:0:10}|?|HF repo $repo changed — weights may differ|high (results change)|$l")
done < <(mf models | python3 -c 'import json,sys
for m in json.load(sys.stdin):
  if m["source"] in ("hf","script"): print(m["id"],m["repo"],m["revision"],sep="\t")')

c_info "checking blender"
bcur=$(mf get system.blender.version); bmaj=${bcur%.*}
blatest=$(curl -sf https://download.blender.org/release/ | grep -o 'Blender[0-9]\+\.[0-9]\+/' | tr -d / | sed 's/Blender//' | sort -V | tail -1)
bfile=$(curl -sf "https://download.blender.org/release/Blender$blatest/" | grep -o "blender-$blatest\.[0-9]*-linux-x64.tar.xz" | sort -V | tail -1)
bnew=$(sed -E 's/blender-(.*)-linux-x64.tar.xz/\1/' <<< "$bfile")
if [[ -n $bnew && $bnew != "$bcur" ]]; then
  r=low; [[ ${bnew%.*} != "$bmaj" ]] && r="med (minor/major bump: export script API)"
  ROWS+=("blender|system|$bcur|$bnew|-|Blender release|$r|$bnew")
else c_ok "blender $bcur up to date"; fi

c_info "checking pip envs (dry-run re-resolve with --upgrade; torch pinned in reqs/*.in)"
while IFS=$'\t' read -r ename py req lock tb; do
  tmp=$(mktemp)
  (cd reqs && uv pip compile -q --python "$ROOT/envs/$ename/bin/python" --torch-backend "$tb" --upgrade \
     "$(basename "$req")" -o "$tmp" 2>/dev/null) || { rm -f "$tmp"; continue; }
  diffs=$(diff <(grep -oE '^[a-zA-Z0-9_.-]+==[^ ]+' "$lock" | sort) <(grep -oE '^[a-zA-Z0-9_.-]+==[^ ]+' "$tmp" | sort) | grep '^>' | sed 's/^> //' | tr '\n' ' ')
  rm -f "$tmp"
  [[ -z $diffs ]] && { c_ok "env $ename up to date"; continue; }
  n=$(wc -w <<< "$diffs")
  ROWS+=("env:$ename|pip|lock|upgraded|$n|${diffs:0:300}|med (transitive pkg bumps)|-")
done < <(mf envs)

if (( ${#ROWS[@]} == 0 )); then c_ok "everything up to date"; exit 0; fi

printf '\n%-30s %-9s %-12s %-24s %-5s %s\n' ITEM TYPE CURRENT LATEST N RISK
for r in "${ROWS[@]}"; do IFS='|' read -r id t cur lat n s risk _ <<< "$r"
  printf '%-30s %-9s %-12s %-24s %-5s %s\n' "$id" "$t" "$cur" "$lat" "$n" "$risk"; done
echo
(( CHECK )) && exit 10

# ---------------------------------------------------------------- select
SEL=()
if (( ${#YES[@]} )); then SEL=("${YES[@]}")
else
  labels=(); for r in "${ROWS[@]}"; do IFS='|' read -r id t cur lat n s risk _ <<< "$r"; labels+=("$id  [$cur -> $lat] ${n} changes, risk $risk"); done
  if command -v gum >/dev/null; then
    mapfile -t picked < <(printf '%s\n' "${labels[@]}" | gum choose --no-limit --header "Select items to update (space=toggle, enter=confirm)")
  elif command -v whiptail >/dev/null; then
    args=(); for l in "${labels[@]}"; do args+=("${l%%  *}" "${l#*  }" OFF); done
    mapfile -t picked < <(whiptail --title "mocap update" --checklist "Select items to update" 25 120 15 "${args[@]}" 3>&1 1>&2 2>&3 | tr -d '"' | tr ' ' '\n')
  else
    PS3="number to toggle, empty line to finish: "; picked=()
    select l in "${labels[@]}"; do [[ -z $l ]] && break; picked+=("$l"); done
  fi
  for p in "${picked[@]}"; do [[ -n $p ]] && SEL+=("${p%%  *}"); done
fi
(( ${#SEL[@]} )) || { c_info "nothing selected"; exit 0; }

confirm() { (( ${#YES[@]} )) && return 0; command -v gum >/dev/null && gum confirm "$1" || { read -rp "$1 [y/N] " a; [[ $a == [Yy]* ]]; }; }

# ---------------------------------------------------------------- apply
git rev-parse --verify -q HEAD >/dev/null || die "commit current state first (git init + commit) so rollback is possible"
[[ -z $(git status --porcelain -- "${STATE_FILES[@]}") ]] || die "manifest/locks have uncommitted changes — commit or stash first"
done_items=()
for id in "${SEL[@]}"; do
  row=$(printf '%s\n' "${ROWS[@]}" | grep "^$id|") || { c_warn "unknown item $id"; continue; }
  IFS='|' read -r _ type cur lat n summ risk new <<< "$row"
  echo; c_info "$id: $cur -> $lat ($n changes, risk $risk)"
  [[ -n $summ ]] && printf '    %s\n' "$summ" | fold -s -w 110 | sed 's/^/    /'
  confirm "Apply update to $id?" || continue

  case $type in
    component)
      mf set "components.$id.ref" "$new"
      only="$id"; env=$(mf get "components.$id.env"); [[ -n $env ]] && only+=",$env"
      [[ $env == comfy ]] && (cd reqs && uv pip compile -q --python "$ROOT/envs/comfy/bin/python" --torch-backend "$(mf get system.cuda_wheel)" \
          --generate-hashes --emit-index-url --custom-compile-command "scripts/install.sh --relock" comfy.in -o ../locks/comfy.txt) || true ;;
    model)
      mid=${id#model:}; mf set "models.$mid.revision" "$new"; mf clear-sha "$mid"
      for m in $(mf models | python3 -c "import json,sys;[print(m['dest']+'/'+f) for m in json.load(sys.stdin) if m['id']=='$mid' for f in m.get('files',[])]"); do rm -f "$ROOT/$m"; done
      only="models" ;;
    system)
      sha=$(curl -sf "https://download.blender.org/release/Blender${new%.*}/blender-$new.sha256" | grep linux-x64 | awk '{print $1}')
      [[ -n $sha ]] || { c_err "no sha256 for blender $new"; continue; }
      mf set system.blender.version "$new"
      mf set system.blender.url "https://download.blender.org/release/Blender${new%.*}/blender-$new-linux-x64.tar.xz"
      mf set system.blender.sha256 "$sha"
      only="blender" ;;
    pip)
      ename=${id#env:}; req=$(mf get "envs.$ename.requirements"); lock=$(mf get "envs.$ename.lock")
      tb=$(mf envs | awk -F'\t' -v e="$ename" '$1==e{print $5}')
      (cd reqs && uv pip compile -q --python "$ROOT/envs/$ename/bin/python" --torch-backend "$tb" --upgrade --generate-hashes \
         --emit-index-url --custom-compile-command "scripts/install.sh --relock" "$(basename "$req")" -o "../$lock")
      only="$ename" ;;
  esac

  if "$ROOT/scripts/install.sh" --only "$only" --yes && "$ROOT/scripts/verify.sh" --quick; then
    git add -A "${STATE_FILES[@]}"
    git commit -qm "update $id: $cur -> $lat" -m "$summ"
    done_items+=("$id"); c_ok "$id updated + committed"
  else
    c_err "$id failed verification — reverting"
    git checkout HEAD -- "${STATE_FILES[@]}"
    "$ROOT/scripts/install.sh" --only "$only" --yes || c_err "revert reinstall failed; run scripts/install.sh"
  fi
done

if (( ${#done_items[@]} )); then
  n=$(git tag -l "env-$(date +%Y%m%d)-*" | wc -l)
  tag="env-$(date +%Y%m%d)-$((n + 1))"
  git tag -a "$tag" -m "updated: ${done_items[*]}"
  c_ok "snapshot tag $tag  (rollback: scripts/update.sh --rollback <previous tag>)"
fi
