fn main() {
    println!("cargo:rerun-if-changed=proto/cerebral/robot_inference/v1/control.proto");
    tonic_build::configure()
        .build_client(true)
        .build_server(true)
        .compile_protos(
            &["proto/cerebral/robot_inference/v1/control.proto"],
            &["proto"],
        )
        .expect("compile robot_inference proto");
}
