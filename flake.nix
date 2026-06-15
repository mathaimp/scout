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
          ];

          shellHook = ''
            export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt

            # Get host GPU driver path
            NIXGL_PATH=$(nixglhost -p)

            # Build additional library paths
            EXTRA_LIBS="${
              pkgs.lib.makeLibraryPath [
                pkgs.libGL
                pkgs.stdenv.cc.cc.lib
              ]
            }"

            # Combine everything (append, don't overwrite!)
            export LD_LIBRARY_PATH="$NIXGL_PATH:$EXTRA_LIBS:$LD_LIBRARY_PATH"
          '';
        };
    };
}
