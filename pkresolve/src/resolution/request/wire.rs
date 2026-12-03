use serde::{de::Error as _, Deserialize, Deserializer};

use super::{normalize_protocols, ResolutionRequest, ResolveRequest};
use crate::HttpProtocol;

pub(super) fn deserialize_protocols<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<HttpProtocol>, D::Error> {
    normalize_protocols(Vec::deserialize(deserializer)?).map_err(D::Error::custom)
}

impl ResolutionRequest {
    pub(crate) fn relay_request(&self) -> &ResolveRequest {
        &self.query
    }
}

impl From<&ResolutionRequest> for ResolveRequest {
    fn from(request: &ResolutionRequest) -> Self {
        request.relay_request().clone()
    }
}

impl From<ResolveRequest> for ResolutionRequest {
    fn from(query: ResolveRequest) -> Self {
        Self::unfiltered(query)
    }
}
