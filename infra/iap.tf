# Who may open the demo: the members of a Google Group, approved one by one in Google
# Groups. The OAuth consent screen, the OAuth client and the IAP settings (access denied
# page) stay in the console: the provider no longer manages OAuth clients for this kind
# of project, and google_iap_settings would write the client secret into the state.
resource "google_iap_web_cloud_run_service_iam_member" "demo_group" {
  location               = google_cloud_run_v2_service.front.location
  cloud_run_service_name = google_cloud_run_v2_service.front.name
  role                   = "roles/iap.httpsResourceAccessor"
  member                 = "group:docagent-demo@googlegroups.com"
}
