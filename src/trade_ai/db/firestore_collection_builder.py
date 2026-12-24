from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from google.api_core.exceptions import AlreadyExists, GoogleAPIError
from google.cloud import firestore
from google.cloud.firestore_v1.base_query import FieldFilter
from pydantic import BaseModel, TypeAdapter, ValidationError

from trade_ai.db.firestore import db
from trade_ai.logger import logger


class FirestoreCollection[T: BaseModel]:
    def __init__(
        self,
        *,
        collection_name: str,
        schema: type[T],
        id_field: str,
    ):
        if not id_field:
            raise ValueError(
                f"Collection '{collection_name}' requires an `id_field` for create() and save()."
            )
        self.schema = schema
        self.id_field = id_field
        self.collection = db.collection(collection_name)
        self.data: T | None = None

    # Creates the document, Fails atomically with AlreadyExists (409)
    def _create(self, *, doc_id: str, data: T, storeDoc: bool = False) -> T:
        """Creates a new document ONLY if `doc_id` does not already exist.
        doesn't save it to `self.data` field, unless storeDoc is True"""
        validated = (
            data if isinstance(data, self.schema) else self.schema.model_validate(data)
        )
        try:
            self.collection.document(doc_id).create(validated.model_dump())
            if storeDoc:
                self.data = validated
            return validated.model_copy(deep=True)
        except AlreadyExists:
            raise FileExistsError(
                f"Document '{doc_id}' already exists in '{self.collection.id}'."
            )

    # Creates the document, Fails atomically with AlreadyExists (409)
    def create(self, *, data: T, storeDoc: bool = True) -> T:
        """Creates a new document using `id_field` ONLY if it does not already exist.
        Also save it to `self.data` field"""

        doc_id = str(getattr(data, self.id_field))
        if not doc_id:
            raise ValueError(
                f"Configured id_field '{self.id_field}' resolved to an empty string."
            )
        return self._create(doc_id=doc_id, data=data, storeDoc=storeDoc)

    # Create or Overwrites the entire document (including timestamp)
    def _save(self, *, doc_id: str, data: T, storeDoc: bool = False) -> T:
        """Validates data and uses the `doc_id`  as the Firestore Document ID.
        doesn't save it to `self.data` field, unless storeDoc is True"""

        validated = (
            data if isinstance(data, self.schema) else self.schema.model_validate(data)
        )
        self.collection.document(doc_id).set(validated.model_dump())
        if storeDoc:
            self.data = validated
        return validated.model_copy(deep=True)

    # Create or Overwrites the entire document (including timestamp)
    def save(self, *, data: T, storeDoc: bool = True) -> T:
        """Validates data and uses the configured `id_field` as the Firestore Document ID.
        Also save it to `self.data` field"""

        doc_id = str(getattr(data, self.id_field))
        if not doc_id:
            raise ValueError(
                f"Configured id_field '{self.id_field}' resolved to an empty string."
            )
        return self._save(doc_id=doc_id, data=data, storeDoc=storeDoc)

    def get(self, *, doc_id: str, storeDoc: bool = False) -> T | None:
        """Fetches the firestore doc, Also save it to `self.data` field before returning if `updateData` is True"""
        snap = self.collection.document(doc_id).get()
        if not snap.exists:
            return None
        validated = self.schema.model_validate(snap.to_dict())
        if storeDoc:
            self.data = validated
        return validated.model_copy(deep=True)

    def find_by(self, *, field: str, value: Any) -> list[T]:
        query = self.collection.where(filter=FieldFilter(field, "==", value))
        return [self.schema.model_validate(doc.to_dict()) for doc in query.stream()]


@dataclass
class ConnectionStatus:
    connected: bool = False
    state_loaded: bool = False
    error: str | None = None


class FirestoreSingleton[T: BaseModel]:
    def __init__(self, *, collection_name: str, fixed_doc_id: str, schema: type[T]):
        self.collection_name = collection_name
        self.fixed_doc_id = fixed_doc_id
        self.schema = schema
        self._collection = db.collection(collection_name)
        self.doc_ref = db.collection(collection_name).document(fixed_doc_id)
        # Keep the loaded singleton state isolated from other wrapper instances.
        self.data: T | None = None
        self.status = self.check_connection_and_state()

    def create(self, *, data: T, storeDoc: bool = True) -> T:
        """Creates the singleton ONLY if it does not already exist."""
        validated = (
            data if isinstance(data, self.schema) else self.schema.model_validate(data)
        )
        try:
            self.doc_ref.create(validated.model_dump())
            if storeDoc:
                self.data = validated
            return validated.model_copy(deep=True)
        except AlreadyExists:
            raise FileExistsError(
                f"Singleton document '{self.fixed_doc_id}' already exists and cannot be created twice."
            )

    def _upsert(self, *, data: T, storeDoc: bool = True) -> T:
        """Creates the singleton if missing, or overwrites it if it already exists."""
        validated = (
            data if isinstance(data, self.schema) else self.schema.model_validate(data)
        )
        self.doc_ref.set(validated.model_dump())
        if storeDoc:
            self.data = validated
        return validated.model_copy(deep=True)

    def update(self, *, partial_data: dict[str, Any], storeDoc: bool = True) -> T:
        """Updates specific fields on an existing singleton and validates the merged schema."""
        current = self.get(storeDoc=False)
        if current is None:
            raise FileNotFoundError(
                f"Singleton document '{self.fixed_doc_id}' does not exist yet. Use create_once() or upsert() first."
            )
        merged = {**current.model_dump(), **partial_data}
        validated = self.schema.model_validate(merged)
        self.doc_ref.update(partial_data)
        if storeDoc:
            self.data = validated
        return validated.model_copy(deep=True)

    def get(self, *, timeout: float = 5.0, storeDoc: bool = True) -> T | None:
        """Fetches the singleton document."""
        snap = self.doc_ref.get(timeout=timeout)
        if not snap.exists:
            return None
        validated = self.schema.model_validate(snap.to_dict())
        if storeDoc:
            self.data = validated
        return validated.model_copy(deep=True)

    def check_connection_and_state(
        self, timeout: float = 5.0, storeDoc: bool = True
    ) -> ConnectionStatus:
        """
        Verifies live network/auth connectivity to Firestore and checks if state is loaded.
        """
        status: ConnectionStatus = ConnectionStatus()
        logger.info("Checking Firestore connection status")
        try:
            # 1. Fetch the configured singleton document to verify Firestore connectivity.
            doc = self.doc_ref.get(timeout=timeout)
            status.connected = True
            # 2. State is loaded when the fixed singleton document exists.
            status.state_loaded = doc.exists
            if doc.exists & storeDoc:
                validated = self.schema.model_validate(doc.to_dict())
                self.data = validated

        except GoogleAPIError as e:
            status.error = f"GCP API Error: {e}"
        except ValidationError as e:
            status.error = f"Invalid singleton document: {e}"
        except Exception as e:
            status.error = f"Connection failed: {e!s}"

        return status


class advanceStageWrapper[T: BaseModel, S: str](FirestoreCollection[T]):
    def __init__(
        self,
        *,
        collection_name: str,
        schema: type[T],
        stage_field: str,
        stage_order: tuple[S, ...],
        id_field: str,
    ):
        super().__init__(
            collection_name=collection_name,
            schema=schema,
            id_field=id_field,
        )

        # 1. Verify stage_field exists on schema
        if stage_field not in schema.model_fields:
            raise ValueError(
                f"Field '{stage_field}' does not exist on schema '{schema.__name__}'."
            )
        if not stage_order:
            raise ValueError("`stage_order` cannot be empty.")

        # 2. Enforce at runtime that every item in stage_order matches the exact type
        #    annotation of `stage_field` (e.g., MODEL_training_stage, Enum, or Literal)
        field_annotation = schema.model_fields[stage_field].annotation
        if field_annotation is None:
            raise TypeError(
                f"Field '{stage_field}' on '{schema.__name__}' has no type annotation."
            )
        stage_adapter = TypeAdapter(field_annotation)
        try:
            validated_stages = tuple(
                stage_adapter.validate_python(stage) for stage in stage_order
            )
        except ValidationError as exc:
            raise TypeError(
                f"`stage_order` contains values incompatible with `{schema.__name__}.{stage_field}` "
                f"(expected {field_annotation}): {exc}"
            ) from exc

        self.stage_field = stage_field
        self.stage_order: tuple[S, ...] = validated_stages

    def update_stage(
        self,
        *,
        doc_id: str,
        new_stage: S,
        enforce_order: bool = True,
        storeDoc: bool = True,
    ) -> T:
        """Updates `self.stage_field` in Firestore and on the returned Pydantic model."""
        if new_stage not in self.stage_order:
            raise ValueError(
                f"Invalid stage '{new_stage}'. Must be one of {self.stage_order}."
            )

        current = self.get(doc_id=doc_id)
        if current is None:
            raise FileNotFoundError(
                f"Document '{doc_id}' not found in '{self.collection.id}'."
            )

        current_stage: S = getattr(current, self.stage_field)

        if enforce_order:
            curr_idx = self.stage_order.index(current_stage)
            next_idx = self.stage_order.index(new_stage)
            if next_idx < curr_idx:
                raise ValueError(
                    f"Invalid stage transition for '{doc_id}': "
                    f"cannot move backward from '{current_stage}' to '{new_stage}'."
                )

        now = datetime.now(UTC)
        # Uses self.stage_field dynamically instead of hardcoded "training_stage"
        self.collection.document(doc_id).update(
            {
                self.stage_field: new_stage,
                "timestamp": firestore.SERVER_TIMESTAMP,
            }
        )

        # Updates self.stage_field dynamically on the returned Pydantic model
        local_update: dict[str, Any] = {self.stage_field: new_stage}
        if "timestamp" in self.schema.model_fields:
            local_update["timestamp"] = now

        # Cache the updated model on the inherited FirestoreCollection instance.
        updated = current.model_copy(update=local_update)
        if storeDoc:
            self.data = updated
        return updated.model_copy(deep=True)

    def advance_stage(self, *, doc_id: str, storeDoc: bool = True) -> T:
        """Advance to the next ordered stage, initializing null stages at the first one."""
        current = self.get(doc_id=doc_id)
        if current is None:
            raise FileNotFoundError(
                f"Document '{doc_id}' not found in '{self.collection.id}'."
            )

        current_stage: S | None = getattr(current, self.stage_field)
        if current_stage is None:
            # A persisted null stage is uninitialized, so start at the first configured stage.
            return self.update_stage(
                doc_id=doc_id,
                new_stage=self.stage_order[0],
                enforce_order=False,
                storeDoc=storeDoc,
            ).model_copy(deep=True)

        curr_idx = self.stage_order.index(current_stage)

        if curr_idx >= len(self.stage_order) - 1:
            raise ValueError(
                f"Document '{doc_id}' is already at final stage '{current_stage}'."
            )

        next_stage = self.stage_order[curr_idx + 1]
        return self.update_stage(doc_id=doc_id, new_stage=next_stage, storeDoc=storeDoc)
