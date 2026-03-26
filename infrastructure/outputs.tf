# outputs.tf

# ---------------------------------------------------------
# Artifact Registry Outputs
# ---------------------------------------------------------
output "registry_url" {
  description = "The URL of the Artifact Registry repository"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${var.registry_id}"
}

output "registry_id" {
  description = "The ID of the Artifact Registry repository"
  value       = google_artifact_registry_repository.omnisight_repo.id
}

# ---------------------------------------------------------
# GKE Cluster Outputs
# ---------------------------------------------------------
output "cluster_name" {
  description = "The name of the GKE Autopilot cluster"
  value       = google_container_cluster.autopilot.name
}

output "cluster_endpoint" {
  description = "The endpoint of the GKE cluster"
  value       = google_container_cluster.autopilot.endpoint
  sensitive   = true
}

output "cluster_ca_certificate" {
  description = "The CA certificate of the GKE cluster"
  value       = google_container_cluster.autopilot.master_auth[0].cluster_ca_certificate
  sensitive   = true
}

output "cluster_location" {
  description = "The location of the GKE cluster"
  value       = google_container_cluster.autopilot.location
}

# ---------------------------------------------------------
# Network Outputs
# ---------------------------------------------------------
output "network_name" {
  description = "The name of the VPC network"
  value       = google_compute_network.vpc.name
}

output "subnet_name" {
  description = "The name of the subnet"
  value       = google_compute_subnetwork.subnet.name
}

# ---------------------------------------------------------
# Helper Commands
# ---------------------------------------------------------
output "gcloud_connect_command" {
  description = "Command to connect to the GKE cluster"
  value       = "gcloud container clusters get-credentials ${var.cluster_name} --region ${var.region} --project ${var.project_id}"
}

output "docker_auth_command" {
  description = "Command to authenticate Docker with Artifact Registry"
  value       = "gcloud auth configure-docker ${var.region}-docker.pkg.dev"
}
