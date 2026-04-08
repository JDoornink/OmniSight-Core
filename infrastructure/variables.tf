# variables.tf

variable "project_id" {
  description = "The GCP project ID"
  type        = string
}

variable "region" {
  description = "The GCP region for resources"
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "dev"
}

# Artifact Registry variables
variable "registry_id" {
  description = "The ID for the Artifact Registry repository"
  type        = string
  default     = "omnisight-registry"
}

# GKE Autopilot variables
variable "cluster_name" {
  description = "The name of the GKE Autopilot cluster"
  type        = string
  default     = "omnisight-cluster"
}

variable "network_name" {
  description = "The name of the VPC network"
  type        = string
  default     = "omnisight-network"
}

variable "subnet_name" {
  description = "The name of the subnet"
  type        = string
  default     = "omnisight-subnet"
}

variable "subnet_cidr" {
  description = "The CIDR range for the subnet"
  type        = string
  default     = "10.0.0.0/24"
}

variable "pods_cidr" {
  description = "The secondary CIDR range for pods"
  type        = string
  default     = "10.1.0.0/16"
}

variable "services_cidr" {
  description = "The secondary CIDR range for services"
  type        = string
  default     = "10.2.0.0/20"
}

# Qdrant Cloud credentials — set in terraform.tfvars (gitignored, never committed)
variable "qdrant_url" {
  description = "Qdrant Cloud cluster URL"
  type        = string
  sensitive   = true
}

variable "qdrant_api_key" {
  description = "Qdrant Cloud API key"
  type        = string
  sensitive   = true
}

# Gemini API key — set in terraform.tfvars (gitignored, never committed)
variable "gemini_api_key" {
  description = "Google Gemini API key for the self-healing agent"
  type        = string
  sensitive   = true
}

# GitHub token — set in terraform.tfvars (gitignored, never committed)
variable "github_token" {
  description = "GitHub PAT for triggering retraining workflows"
  type        = string
  sensitive   = true
}
