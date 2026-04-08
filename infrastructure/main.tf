# main.tf

terraform {
  required_version = ">= 1.0.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# Read GCP access token from the authenticated gcloud session
data "google_client_config" "default" {}

# Kubernetes provider — connects to the GKE cluster using GCP credentials
provider "kubernetes" {
  host                   = "https://${google_container_cluster.autopilot.endpoint}"
  token                  = data.google_client_config.default.access_token
  cluster_ca_certificate = base64decode(google_container_cluster.autopilot.master_auth[0].cluster_ca_certificate)
}

# Enable required GCP APIs
resource "google_project_service" "apis" {
  for_each = toset([
    "container.googleapis.com",
    "artifactregistry.googleapis.com",
    "compute.googleapis.com",
  ])

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# ---------------------------------------------------------
# Artifact Registry
# ---------------------------------------------------------
resource "google_artifact_registry_repository" "omnisight_repo" {
  location      = var.region
  repository_id = var.registry_id
  description   = "Docker repository for OmniSight AI components"
  format        = "DOCKER"

  docker_config {
    immutable_tags = false
  }

  labels = {
    environment = var.environment
    managed_by  = "terraform"
  }

  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------
# VPC Network
# ---------------------------------------------------------
resource "google_compute_network" "vpc" {
  name                    = var.network_name
  auto_create_subnetworks = false
  project                 = var.project_id

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "subnet" {
  name          = var.subnet_name
  ip_cidr_range = var.subnet_cidr
  region        = var.region
  network       = google_compute_network.vpc.id
  project       = var.project_id

  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = var.pods_cidr
  }

  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = var.services_cidr
  }

  private_ip_google_access = true
}

# ---------------------------------------------------------
# GKE Autopilot Cluster
# ---------------------------------------------------------
resource "google_container_cluster" "autopilot" {
  name     = var.cluster_name
  location = var.region
  project  = var.project_id

  # Enable Autopilot mode
  enable_autopilot = true

  network    = google_compute_network.vpc.name
  subnetwork = google_compute_subnetwork.subnet.name

  ip_allocation_policy {
    cluster_secondary_range_name  = "pods"
    services_secondary_range_name = "services"
  }

  # Release channel for automatic upgrades
  release_channel {
    channel = "REGULAR"
  }

  # Vertical Pod Autoscaling (enabled by default in Autopilot)
  vertical_pod_autoscaling {
    enabled = true
  }

  # Deletion protection - set to false for dev environments
  deletion_protection = var.environment == "prod" ? true : false

  depends_on = [
    google_project_service.apis,
    google_compute_subnetwork.subnet
  ]
}

# ---------------------------------------------------------
# IAM — GitHub Actions service account
# ---------------------------------------------------------
resource "google_project_iam_member" "github_actions_container_developer" {
  project = var.project_id
  role    = "roles/container.developer"
  member  = "serviceAccount:github-actions-sa@${var.project_id}.iam.gserviceaccount.com"
}

# ---------------------------------------------------------
# Kubernetes Secret — Qdrant credentials
# Values come from terraform.tfvars (gitignored)
# ---------------------------------------------------------
resource "kubernetes_secret" "qdrant_credentials" {
  metadata {
    name = "qdrant-credentials"
  }

  data = {
    QDRANT_URL     = var.qdrant_url
    QDRANT_API_KEY = var.qdrant_api_key
  }

  depends_on = [google_container_cluster.autopilot]
}

# ---------------------------------------------------------
# Kubernetes Secret — Gemini API key for self-healing agent
# ---------------------------------------------------------
resource "kubernetes_secret" "gemini_credentials" {
  metadata {
    name = "gemini-credentials"
  }

  data = {
    api-key = var.gemini_api_key
  }

  depends_on = [google_container_cluster.autopilot]
}

# ---------------------------------------------------------
# Kubernetes Secret — GitHub token for retraining dispatch
# ---------------------------------------------------------
resource "kubernetes_secret" "github_token" {
  metadata {
    name = "github-token"
  }

  data = {
    token = var.github_token
  }

  depends_on = [google_container_cluster.autopilot]
}
