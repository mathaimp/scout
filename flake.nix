{
  description = "dev shell with pixi and cuda out of the box";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    nix-gl-host.url = "github:numtide/nix-gl-host";
  };

  outputs =
    {
      self,
      nixpkgs,
      nix-gl-host,
    }:
    let
      pkgs = import nixpkgs {
        system = "x86_64-linux";
        config.allowUnfree = true;
        config.cudaSupport = true;
      };
    in
    {
      devShells.x86_64-linux.default =
        with pkgs;
        mkShell {

          packages = [
            nix-gl-host.defaultPackage.x86_64-linux
            pixi
            # git wrapper: scrub LD_LIBRARY_PATH so git resolves libs from
            # its own closure — any LDP-visible pcre2 (nix or conda) makes
            # the linker print "no version information available", which
            # lazygit treats as a fatal error. Nothing git runs needs LDP.
            (pkgs.writeShellScriptBin "git" ''
              exec env -u LD_LIBRARY_PATH ${pkgs.git}/bin/git "$@"
            '')
          ];

          shellHook = ''
              export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt

              # NOTE: nixglhost is deliberately NOT run here. Driver
              # discovery costs ~14s of patchelf per call and is
              # self-poisoned when its own output is already on
              # LD_LIBRARY_PATH (which it is, after the first activation).
              # .envrc instead sources a one-shot cached result — see there.

              # Build additional library paths
              EXTRA_LIBS="${
                pkgs.lib.makeLibraryPath [
                  pkgs.libGL
                  pkgs.stdenv.cc.cc.lib
                ]
              }"

            export LD_LIBRARY_PATH="$EXTRA_LIBS:$LD_LIBRARY_PATH"

            export SCOUT_NIX_LIBS="${
              pkgs.lib.makeLibraryPath [
                pkgs.libGL
                pkgs.glfw
                pkgs.wayland
                pkgs.libx11
              ]
            }"
          '';
        };
    };
}
