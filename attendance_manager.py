"""
Attendance Manager Module
Handles marking, retrieving, and analyzing attendance records.
"""
import os
import csv
from datetime import datetime, timedelta
from collections import defaultdict
import config


class AttendanceManager:
    """Manages attendance records stored in CSV files."""

    def __init__(self):
        os.makedirs(config.ATTENDANCE_DIR, exist_ok=True)
        self._recent_marks = {}  # Track recent attendance to prevent duplicates

    def _get_csv_path(self, date=None):
        """Get the CSV file path for a given date."""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        return os.path.join(config.ATTENDANCE_DIR, f"attendance_{date}.csv")

    def _ensure_csv_header(self, filepath):
        """Ensure CSV file has a header row."""
        if not os.path.exists(filepath):
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Name", "Date", "Time", "Confidence", "Status"])

    def mark_attendance(self, name, confidence):
        """
        Mark attendance for a recognized person.
        Returns status of the operation.
        """
        if name == "Unknown":
            return {"status": "skipped", "message": "Unknown person, attendance not marked."}

        now = datetime.now()

        # Check for duplicate within the time window
        if name in self._recent_marks:
            last_mark = self._recent_marks[name]
            time_diff = (now - last_mark).total_seconds() / 60
            if time_diff < config.DUPLICATE_WINDOW_MINUTES:
                remaining = int(config.DUPLICATE_WINDOW_MINUTES - time_diff)
                return {
                    "status": "duplicate",
                    "message": f"Attendance already marked for {name}. Next mark available in {remaining} min."
                }

        # Also check the CSV file for today
        date_str = now.strftime("%Y-%m-%d")
        csv_path = self._get_csv_path(date_str)
        self._ensure_csv_header(csv_path)

        # Check if already marked today
        if os.path.exists(csv_path):
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("Name") == name:
                        row_time = datetime.strptime(
                            f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S"
                        )
                        time_diff = (now - row_time).total_seconds() / 60
                        if time_diff < config.DUPLICATE_WINDOW_MINUTES:
                            return {
                                "status": "duplicate",
                                "message": f"Attendance already marked for {name} today."
                            }

        # Mark attendance
        time_str = now.strftime("%H:%M:%S")
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([name, date_str, time_str, f"{confidence}%", "Present"])

        self._recent_marks[name] = now

        return {
            "status": "success",
            "message": f"Attendance marked for {name} at {time_str}",
            "name": name,
            "date": date_str,
            "time": time_str,
            "confidence": confidence
        }

    def get_today_attendance(self):
        """Get today's attendance records."""
        return self.get_attendance_by_date(datetime.now().strftime("%Y-%m-%d"))

    def get_attendance_by_date(self, date):
        """Get attendance records for a specific date."""
        csv_path = self._get_csv_path(date)
        records = []

        if os.path.exists(csv_path):
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))

        return records

    def get_attendance_range(self, start_date, end_date):
        """Get attendance records for a date range."""
        records = []
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        current = start

        while current <= end:
            date_str = current.strftime("%Y-%m-%d")
            daily_records = self.get_attendance_by_date(date_str)
            records.extend(daily_records)
            current += timedelta(days=1)

        return records

    def get_monthly_summary(self, year, month):
        """Get monthly attendance summary."""
        summary = defaultdict(lambda: {
            "total_days": 0,
            "dates": [],
            "first_seen": None,
            "last_seen": None
        })

        # Iterate through all days of the month
        start_date = datetime(year, month, 1)
        if month == 12:
            end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
        else:
            end_date = datetime(year, month + 1, 1) - timedelta(days=1)

        current = start_date
        total_working_days = 0

        while current <= end_date:
            if current.weekday() < 5:  # Monday to Friday
                total_working_days += 1
            date_str = current.strftime("%Y-%m-%d")
            records = self.get_attendance_by_date(date_str)

            # Track unique names per day
            daily_names = set()
            for record in records:
                name = record.get("Name", "Unknown")
                if name != "Unknown" and name not in daily_names:
                    daily_names.add(name)
                    if summary[name]["first_seen"] is None:
                        summary[name]["first_seen"] = record.get("Time", "")
                    summary[name]["last_seen"] = record.get("Time", "")
                    summary[name]["total_days"] += 1
                    summary[name]["dates"].append(date_str)

            current += timedelta(days=1)

        result = []
        for name, data in sorted(summary.items()):
            attendance_pct = round((data["total_days"] / max(total_working_days, 1)) * 100, 1)
            result.append({
                "name": name,
                "total_days": data["total_days"],
                "total_working_days": total_working_days,
                "attendance_percentage": attendance_pct,
                "dates": data["dates"]
            })

        return result

    def get_statistics(self):
        """Get overall attendance statistics."""
        all_dates = []
        all_records = []

        if os.path.exists(config.ATTENDANCE_DIR):
            for filename in sorted(os.listdir(config.ATTENDANCE_DIR)):
                if filename.startswith("attendance_") and filename.endswith(".csv"):
                    date_str = filename.replace("attendance_", "").replace(".csv", "")
                    all_dates.append(date_str)
                    records = self.get_attendance_by_date(date_str)
                    all_records.extend(records)

        # Count unique people
        unique_people = set(r.get("Name") for r in all_records if r.get("Name") != "Unknown")

        # Today's count
        today_records = self.get_today_attendance()
        today_unique = set(r.get("Name") for r in today_records if r.get("Name") != "Unknown")

        # Average per day
        daily_counts = defaultdict(set)
        for record in all_records:
            if record.get("Name") != "Unknown":
                daily_counts[record.get("Date")].add(record.get("Name"))

        avg_daily = 0
        if daily_counts:
            avg_daily = round(
                sum(len(names) for names in daily_counts.values()) / len(daily_counts), 1
            )

        return {
            "total_records": len(all_records),
            "total_unique_people": len(unique_people),
            "total_days_tracked": len(all_dates),
            "today_count": len(today_unique),
            "today_records": today_records,
            "average_daily": avg_daily,
            "all_dates": all_dates
        }

    def get_csv_content(self, date):
        """Get raw CSV content for download."""
        csv_path = self._get_csv_path(date)
        if os.path.exists(csv_path):
            with open(csv_path, "r", encoding="utf-8") as f:
                return f.read()
        return None

    def get_all_csv_content(self):
        """Get all attendance records as a single CSV."""
        lines = ["Name,Date,Time,Confidence,Status\n"]

        if os.path.exists(config.ATTENDANCE_DIR):
            for filename in sorted(os.listdir(config.ATTENDANCE_DIR)):
                if filename.startswith("attendance_") and filename.endswith(".csv"):
                    filepath = os.path.join(config.ATTENDANCE_DIR, filename)
                    with open(filepath, "r", encoding="utf-8") as f:
                        reader = csv.reader(f)
                        next(reader, None)  # Skip header
                        for row in reader:
                            lines.append(",".join(row) + "\n")

        return "".join(lines)
