# main.tf

provider "google" {
  project = "your-gcp-project-id" # Replace with your actual Project ID
  region  = "us-central1"
}

resource "google_artifact_registry_repository" "omnisight_repo" {
  location      = "us-central1"
  repository_id = "omnisight-registry"
  description   = "Docker repository for OmniSight AI components"
  format        = "DOCKER"

  # DevOps Best Practice: Prevents overwriting tags like 'latest'
  docker_config {
    immutable_tags = true
  }
}

output "registry_url" {
  value = "${google_artifact_registry_repository.omnisight_repo.location}-docker.pkg.dev/your-gcp-project-id/omnisight-registry"
}