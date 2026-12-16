terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
  # For real use, configure a remote backend (S3 + DynamoDB lock) here.
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = var.project }
  }
}
