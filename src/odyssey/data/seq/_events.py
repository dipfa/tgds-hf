# Modified by dipfa

"""Events processor module for patient sequence generation."""

from typing import Dict, List

import pandas as pd
from dateutil import parser

from odyssey.data.constants import CAU, DX, LAB, MED, PROC, VIT
from odyssey.data.seq._data_containers import PatientData
from odyssey.data.seq._tokens import TokenConfig


class EventProcessor:
    """Process events dataframes.

    Parameters
    ----------
    token_config : TokenConfig
        Token configuration

    """

    def __init__(self, token_config: TokenConfig):
        """Initialize the event processor."""
        self.token_config = token_config

    def edit_event_datetimes(
        self,
        row: pd.Series,
        encounter_row: pd.Series,
        concept_name: str,
    ) -> pd.Series:
        """Edit the datetimes of events to fit within the encounter time frame.

        Parameters
        ----------
        row : pd.Series
            Events row
        encounter_row : pd.Series
            Encounter row
        concept_name : str
            Name of the event concept

        Returns
        -------
        pd.Series
            Updated row with edited datetimes

        """
        if row["length"] == 0:
            return row
        dates = []
        date_column = f"{concept_name}_dates"
        
        for i, date in enumerate(row[date_column]):
            encounter_index = encounter_row["encounter_ids"].index(
                row["encounter_ids"][i],
            )
            encounter_start = encounter_row["starts"][encounter_index]
            encounter_end = encounter_row["ends"][encounter_index]
            start_parsed = parser.parse(encounter_start)
            end_parsed = parser.parse(encounter_end)
            date_parsed = parser.parse(date)
            enc_date = date
            if date_parsed < start_parsed:
                enc_date = encounter_start
            elif date_parsed > end_parsed:
                enc_date = encounter_end
            dates.append(enc_date)
        row[date_column] = dates

        return row

    def _update_encounter_order(
        self,
        encounter_order: Dict[str, int],
        eq_encounters: Dict[str, List[str]],
    ) -> Dict[str, int]:
        """Update the encounter order based on the equal encounters."""
        if eq_encounters == {}:
            return encounter_order
        visited = set()
        for encounter, eq_encs in eq_encounters.items():
            if encounter in encounter_order:
                for eq_enc in eq_encs:
                    if eq_enc in visited:
                        continue
                    new_order = min(
                        encounter_order[eq_enc],
                        encounter_order[encounter],
                    )
                    encounter_order[eq_enc] = new_order
                    encounter_order[encounter] = new_order
                    visited.add(encounter)

        return encounter_order

    def _concat_conditions(
        self,
        encounter_conditions: Dict[str, List[str]],
        encounter_order: Dict[str, int],
    ) -> Dict[int, List[str]]:
        """Concatenate the conditions of the encounters using the encounter order."""
        order_groups = {}
        for encounter, order in encounter_order.items():
            if order not in order_groups:
                order_groups[order] = [encounter]
            else:
                order_groups[order].append(encounter)

        concatenated_conditions = {}
        for order, encounters in order_groups.items():
            all_conditions = []
            for encounter in encounters:
                all_conditions.extend(encounter_conditions.get(encounter, []))
            concatenated_conditions[order] = all_conditions

        return concatenated_conditions

    def calculate_time_after_admission(
        self,
        row: pd.Series,
        encounter_row: pd.Series,
    ) -> pd.Series:
        """Calculate the time of the events after the admission."""
        elapsed_times = []
        for event_time, encounter_id in zip(row["dx_dates"], row["encounter_ids"]):
            encounter_index = encounter_row["encounter_ids"].index(encounter_id)
            start_time = encounter_row["starts"][encounter_index]
            start_time = parser.parse(start_time)
            event_time_ = parser.parse(event_time)
            elapsed_time = round((event_time_ - start_time).total_seconds() / 3600, 2)
            elapsed_times.append(elapsed_time)
        row["elapsed_time"] = elapsed_times

        return row

    def combine_events(
        self,
        patient_data: PatientData,
    ) -> pd.DataFrame:
        """Combine the events of different concepts.

        Parameters
        ----------
        patient_data : PatientData
            Patient data

        Returns
        -------
        pd.DataFrame
            Combined events

        """
        
        conditions = patient_data.events[DX].data
        conditions["type_ids"] = [None] * len(conditions)
        if patient_data.conditions is not None:
            conditions["encounter_conditions"] = [None] * len(conditions)

        for i in range(len(conditions)):
            dx_codes = conditions.iloc[i]["dx_codes"]
            dx_codes = [code.upper() for code in dx_codes]
            
            # cau_codes = patient_data.events[CAU].data.iloc[i]["cau_codes"]
            # cau_codes = [code for code in cau_codes]

            proc_codes = patient_data.events[PROC].data.iloc[i]["proc_codes"]
            proc_codes = [code.upper() for code in proc_codes]

            vit_codes = patient_data.events[VIT].data.iloc[i]["vit_codes"]
            vit_codes = [code.upper() for code in vit_codes]
            vit_bins = patient_data.events[VIT].data.iloc[i]["binned_values"]
            vit_codes = [f"{el1}_{el2}" for el1, el2 in zip(vit_codes, vit_bins)]
            
            lab_codes = patient_data.events[LAB].data.iloc[i]["lab_codes"]
            lab_codes = [code.upper() for code in lab_codes]
            lab_bins = patient_data.events[LAB].data.iloc[i]["binned_values"]
            lab_codes = [f"{el1}_{el2}" for el1, el2 in zip(lab_codes, lab_bins)]
            
            med_codes = patient_data.events[MED].data.iloc[i]["med_codes"]
            med_codes = [code.upper() for code in med_codes]
            med_bins = patient_data.events[MED].data.iloc[i]["binned_values"]
            med_codes = [f"{el1}_{el2}" for el1, el2 in zip(med_codes, med_bins)]

            # cau_type_ids = [self.token_config.token_type_mapping.get(CAU)] * len(
            #     cau_codes
            # )
            dx_type_ids = [self.token_config.token_type_mapping.get(DX)] * len(
                dx_codes
            )
            proc_type_ids = [self.token_config.token_type_mapping.get(PROC)] * len(
                proc_codes
            )
            vit_type_ids = [self.token_config.token_type_mapping.get(VIT)] * len(
                vit_codes
            )
            lab_type_ids = [self.token_config.token_type_mapping.get(LAB)] * len(
                lab_codes
            )
            med_type_ids = [self.token_config.token_type_mapping.get(MED)] * len(
                med_codes
            )
            
            dx_dates = conditions.iloc[i]["dx_dates"]
            # cau_dates = patient_data.events[CAU].data.iloc[i]["cau_dates"]
            proc_dates = patient_data.events[PROC].data.iloc[i]["proc_dates"]
            vit_dates = patient_data.events[VIT].data.iloc[i]["vit_dates"]
            lab_dates = patient_data.events[LAB].data.iloc[i]["lab_dates"]
            med_dates = patient_data.events[MED].data.iloc[i]["med_dates"]

            dx_encounters = conditions.iloc[i]["encounter_ids"]
            # cau_encounters = patient_data.events[CAU].data.iloc[i]["encounter_ids"]
            proc_encounters = patient_data.events[PROC].data.iloc[i]["encounter_ids"]
            vit_encounters = patient_data.events[VIT].data.iloc[i]["encounter_ids"]
            lab_encounters = patient_data.events[LAB].data.iloc[i]["encounter_ids"]
            med_encounters = patient_data.events[MED].data.iloc[i]["encounter_ids"]
            
            """ # incl. causes
            combined_codes = cau_codes + dx_codes + proc_codes + vit_codes + lab_codes + med_codes
            combined_dates = cau_dates + dx_dates + proc_dates + vit_dates + lab_dates + med_dates
            combined_encounters = cau_encounters + dx_encounters + proc_encounters + vit_encounters + lab_encounters + med_encounters
            combined_type_ids = cau_type_ids + dx_type_ids + proc_type_ids + vit_type_ids + lab_type_ids + med_type_ids
            """
            import numpy as np
            combined_codes = np.concatenate([dx_codes, proc_codes, vit_codes, lab_codes, med_codes])
            combined_dates = np.concatenate([dx_dates, proc_dates, vit_dates, lab_dates, med_dates])
            combined_encounters = np.concatenate([dx_encounters, proc_encounters, vit_encounters, lab_encounters, med_encounters])
            combined_type_ids = np.concatenate([dx_type_ids, proc_type_ids, vit_type_ids, lab_type_ids, med_type_ids])
            
            encounter_order = {
                encounter: i
                for i, encounter in enumerate(
                    patient_data.encounters.iloc[i]["encounter_ids"]
                )
            }

            combined = sorted(
                zip(
                    combined_dates,
                    combined_codes,
                    combined_encounters,
                    combined_type_ids,
                ),
                key=lambda x: (x[0], encounter_order.get(x[2])),
            )
            sorted_dates, sorted_codes, sorted_encounters, sorted_type_ids = (
                zip(*combined) if combined else ([], [], [], [])
            )

            if patient_data.conditions is not None:
                cond_codes = patient_data.conditions.iloc[i]["encounter_conditions"]
                # keep the conditions of the existing encounters
                filtered_conditions = {
                    k: v for k, v in cond_codes.items() if k in combined_encounters
                }
                sorted_conditions = dict(
                    sorted(
                        filtered_conditions.items(),
                        key=lambda item: encounter_order.get(item[0], float("inf")),
                    ),
                )
                # Concat conditions if their encounters are equal
                encounter_order_eq = self._update_encounter_order(
                    encounter_order,
                    patient_data.encounters.iloc[i]["eq_encounters"],
                )
                concatenated_conditions = self._concat_conditions(
                    sorted_conditions,
                    encounter_order_eq,
                )
                conditions.at[i, "encounter_conditions"] = [concatenated_conditions]

            conditions.at[i, "dx_dates"] = list(sorted_dates)
            conditions.at[i, "dx_codes"] = list(sorted_codes)
            conditions.at[i, "encounter_ids"] = list(sorted_encounters)
            conditions.at[i, "type_ids"] = list(sorted_type_ids)
            conditions.at[i, "length"] = len(sorted_dates)
        
        return conditions
