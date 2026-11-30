# The two Cloud Run services. Terraform owns the service and who may call it; the
# deployment (deploy.yml) owns what runs in it: the image of each commit and the
# settings of deploy/api.env.yaml. Hence the ignored fields below.
locals {
  # Only used if Terraform ever creates a service from scratch: the next deployment
  # replaces it with the real image.
  placeholder_image = "us-docker.pkg.dev/cloudrun/container/hello"
}

resource "google_cloud_run_v2_service" "api" {
  name     = "docagent-api"
  location = local.region
  ingress  = "INGRESS_TRAFFIC_ALL" # but private: only callers with run.invoker get in

  template {
    service_account = google_service_account.run.email

    scaling {
      min_instance_count = 0 # nothing to pay when idle
      max_instance_count = 1 # a cost that cannot run away
    }

    containers {
      image = local.placeholder_image

      ports {
        container_port = 8000
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "4Gi"
        }
        cpu_idle          = false # translations and agent runs go on after the 202
        startup_cpu_boost = true  # torch and the e5 model load faster
      }
    }
  }

  lifecycle {
    ignore_changes = [
      client,
      client_version,
      template[0].containers[0].image,
      template[0].containers[0].env,
    ]
  }
}

resource "google_cloud_run_v2_service" "front" {
  name        = "docagent-front"
  location    = local.region
  ingress     = "INGRESS_TRAFFIC_ALL"
  iap_enabled = true # Google sign-in, members of the demo group only

  template {
    service_account  = google_service_account.front.email
    session_affinity = true
    timeout          = "3600s"

    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }

    containers {
      image   = local.placeholder_image
      command = ["streamlit"]
      args    = ["run", "front/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

      ports {
        container_port = 8501
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle          = true # CPU only while a request is served
        startup_cpu_boost = true
      }
    }
  }

  lifecycle {
    ignore_changes = [
      client,
      client_version,
      template[0].containers[0].image,
      template[0].containers[0].env,
    ]
  }
}

# Who may call the services
resource "google_cloud_run_v2_service_iam_member" "api_invoker" {
  for_each = {
    front    = google_service_account.front.member    # the front end, with its ID token
    deployer = google_service_account.deployer.member # the /health check after a deployment
  }

  location = google_cloud_run_v2_service.api.location
  name     = google_cloud_run_v2_service.api.name
  role     = "roles/run.invoker"
  member   = each.value
}

resource "google_cloud_run_v2_service_iam_member" "front_iap" {
  location = google_cloud_run_v2_service.front.location
  name     = google_cloud_run_v2_service.front.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${local.iap_agent}" # IAP forwards the signed-in visitors
}
