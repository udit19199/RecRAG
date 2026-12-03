Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=2999027f246de1be ===
Gold sentences and facts:
Sentence 0: The Curtiss NC (Curtiss Navy Curtiss, nicknamed "Nancy boat" or "Nancy") was a flying boat built by Curtiss Aeroplane and Motor Company and used by the United States Navy from 1918 through the early 1920s. Ten of these aircraft were built, the most famous of which is the NC-4, the first airplane to make a transatlantic flight. The NC-4 is preserved in the National Museum of Naval Aviation, at NAS Pensacola, Florida.
  Fact 0.0: The Curtiss NC is also called the Curtiss Navy Curtiss.
  Fact 0.1: The Curtiss NC is nicknamed 'Nancy boat' or 'Nancy'.
  Fact 0.2: The Curtiss NC was a flying boat.
  Fact 0.3: The Curtiss NC was built by Curtiss Aeroplane and Motor Company.
  Fact 0.4: The Curtiss NC was used by the United States Navy from 1918 through the early 1920s.
  Fact 0.5: Ten Curtiss NC aircraft were built.
  Fact 0.6: The NC-4 is the most famous of the Curtiss NC aircraft.
  Fact 0.7: The NC-4 was the first airplane to make a transatlantic flight.
  Fact 0.8: The NC-4 is preserved in the National Museum of Naval Aviation.
  Fact 0.9: The National Museum of Naval Aviation is at NAS Pensacola, Florida.
Sentence 1: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 1.0: The Sea, Air, and Land Teams are commonly abbreviated as the Navy SEALs.
  Fact 1.1: The Navy SEALs are the United States Navy's primary special operations force.
  Fact 1.2: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 1.3: Among the main functions of the Navy SEALs is conducting small-unit maritime military operations.
  Fact 1.4: The small-unit maritime military operations of the Navy SEALs originate from, and return to, a river, ocean, swamp, delta, or coastline.
  Fact 1.5: The Navy SEALs are trained to operate in all environments (Sea, Air, and Land).
  Fact 1.6: The Navy SEALs are named for the environments (Sea, Air, and Land) in which they are trained to operate.
Sentence 2: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 2.0: The first major warships produced by the U.S. Navy after World War II (and in the Cold War) were 'frigates'.
  Fact 2.1: The frigates were originally designated destroyer leaders.
  Fact 2.2: The frigates were reclassified in 1975 as guided missile cruisers, except those that became guided missile destroyers.
  Fact 2.3: The frigates grew out of the last all-gun destroyers of the 1950s.
  Fact 2.4: In the middle 1970s, the 's' ships entered service, optimized for anti-submarine warfare.
  Fact 2.5: A special class of guided missile destroyers was produced for the Shah of Iran.
  Fact 2.6: Due to the Iranian Revolution, the guided missile destroyers produced for the Shah of Iran could not be delivered.
  Fact 2.7: The guided missile destroyers produced for the Shah of Iran were added to the U.S. Navy.

Retrieved items:
<item 1>
USS Watts (DD-567)
USS "Watts" (DD-567) was a "Fletcher"-class destroyer of the United States Navy. It was named for Captain John Watts ("ca."1778–1823), who fought French
privateers during the Quasi-War with France.
</item 1>

<item 2>
Canadian Armed Forces
This unified institution consists of sea, land, and air elements referred to as the Royal Canadian Navy (RCN), Canadian Army, and Royal Canadian Air Force
(RCAF). Personnel may belong to either the Regular Force or the Reserve Force, which has four sub-components: the Primary Reserve, Supplementary Reserve, Cadet
Organizations Administration and Training Service, and the Canadian Rangers. Under the National Defence Act, the Canadian Armed Forces are an entity separate
and distinct from the Department of National Defence (the federal government department responsible for administration and formation of defence policy), which
also exists as the civilian support system for the Forces.
</item 2>

<item 3>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 3>

<item 4>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 4>

<item 5>
USS Dextrous (AM-341)
USS "Dextrous" (AM-341) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 5>

<item 6>
List of destroyer classes of the United States Navy
The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer
leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the
1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah
of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
</item 6>

<item 7>
USS Goff (DD-247)
USS "Goff" (DD-247) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Secretary of the Navy Nathan Goff, Jr.
</item 7>

<item 8>
USS Tarawa (CV-40)
USS "Tarawa" (CV/CVA/CVS-40, AVT-12) was one of 24 s built during and shortly after World War II for the United States Navy. The ship was the first US Navy ship
to bear the name, and was named for the bloody 1943 Battle of Tarawa. "Tarawa" was commissioned in December 1945, too late to serve in World War II. After
serving a short time in the Far East, she was decommissioned in 1949. She was soon recommissioned after the Korean War began, serving in the Atlantic as a
replacement for carriers sent to Korea. In the early 1950s, she was redesignated an attack carrier (CVA) and then an antisubmarine warfare carrier (CVS). Except
for one tour in the Far East, she spent her entire second career operating in the Atlantic and Caribbean. Consequently, "Tarawa" was the only ship of her class
to never see combat action.
</item 8>

<item 9>
USS Kilty (DD-137)
USS "Kilty" (DD–137) was a "Wickes"-class destroyer in the United States Navy. She was the first ship named for Admiral Augustus Kilty.
</item 9>

<item 10>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 10>

<item 11>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 11>

<item 12>
List of destroyer classes of the Royal Navy
This is a list of destroyer classes of the Royal Navy of the United Kingdom, organised chronologically by entry into service.
</item 12>

<item 13>
National Center for State Courts
The National Center for State Courts (NCSC) is a non-profit organization charged with improving judicial administration in the United States and around the
world. It functions as a think-tank, library, non-profit consulting firm for the courts, advocate for judicial and legislative reform, and a center of education
in the field of judicial administration.
</item 13>

<item 14>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 14>

<item 15>
HMS Laforey (G99)
HMS "Laforey" was a L-class destroyer of the Royal Navy. She was commissioned in and served during the Second World War, and was torpedoed and sunk by a U-boat
in 1944. She had been adopted by the civil community of Northampton in November 1941.
</item 15>

<item 16>
USS Daly (DD-519)
USS "Daly" (DD-519), a "Fletcher"-class destroyer, was a ship of the United States Navy named for Marine Sergeant Major Daniel Daly, (1873–1937), one of the
very few people to be twice awarded the Medal of Honor.
</item 16>

<item 17>
Seal River (Manitoba)
The Seal River is a river in the Northern Region of Manitoba, Canada. It travels from Shethanei Lake to the Hudson Bay. The river was nominated for the Canadian
Heritage Rivers System in 1987 and was officially listed in 1992.
</item 17>

<item 18>
Curtiss NC
The Curtiss NC (Curtiss Navy Curtiss, nicknamed "Nancy boat" or "Nancy") was a flying boat built by Curtiss Aeroplane and Motor Company and used by the United
States Navy from 1918 through the early 1920s. Ten of these aircraft were built, the most famous of which is the NC-4, the first airplane to make a
transatlantic flight. The NC-4 is preserved in the National Museum of Naval Aviation, at NAS Pensacola, Florida.
</item 18>

<item 19>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 19>

<item 20>
USS Brownson (DD-868)
USS "Brownson" (DD-868), a "Gearing"-class destroyer, was the second ship of the United States Navy to be named for Rear Admiral Willard H. Brownson, USN
(1845–1935).
</item 20>

<item 21>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 21>

<item 22>
Kearsarge-class battleship
The "Kearsarge"-class battleships were two pre-dreadnought battleships built for the United States Navy at the beginning of the 20th century. They were designed
to be used for coastal defense. Both of the ships, and , were authorized in 1895 and commissioned in 1900. Neither ship participated in a major battle, although
they participated in the Great White Fleet, the oldest ships on the cruise. "Kentucky" was decommissioned in 1920 and sold for scrap in 1923. "Kearsarge" was
also decommissioned in 1920, although it was then converted into a crane ship, and served in that capacity until scrapping in 1955.
</item 22>

<item 23>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 23>

<item 24>
USS Severn (1867)
The first USS "Severn" was a wooden screw sloop of war in commission in the United States Navy from 1869 to 1871. She was named for Severn River in Maryland.
</item 24>

<item 25>
Western Air Defense Sector
The WADS is one of two Sectors responsible to the North American Aerospace Defense Command (NORAD) and the Continental NORAD Region for peacetime air
sovereignty, strategic air defense, and airborne counter-drug operations in the continental United States. The other sector is the Eastern Air Defense Sector
(EADS). There was a third Sector, the Southeast Air Defense Sector, located at Tyndall Air Force Base in Florida; but it was closed in 2006.
</item 25>

<item 26>
USS Don (1862)
USS "Don" (1862) was a captured British steam-operated cargo ship acquired by the Union Navy from the prize court during the American Civil War.
</item 26>

<item 27>
United States Naval Institute
The United States Naval Institute (USNI), based in Annapolis, Maryland, is a private, non-profit, professional military association that seeks to offer
independent, nonpartisan forums for debate of national defense and security issues. In addition to publishing magazines and books, the Naval Institute holds
several annual conferences.
</item 27>

<item 28>
Seal Online
After two years, a website was created for Seal Online. It had a post announcing the arrival of Seal Online in English to the United States. The English Seal
Online was finally released on 19 November 2007 at 8pm EST by YNK Interactive.
</item 28>

<item 29>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 29>

<item 30>
USS Clara Dolsen (1862)
USS "Clara Dolsen" (1862) was a large steamer captured by the Union Navy during the American Civil War. She served the Union Navy in river operations and as an
"receiving ship" auxiliary.
</item 30>

<item 31>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 31>

<item 32>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 32>

<item 33>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 33>

<item 34>
USS Kane (DD-235)
USS "Kane" (DD-235/APD-18) was a "Clemson"-class destroyer in the United States Navy during World War II. She was the first ship named for Elisha Kent Kane.
</item 34>

<item 35>
Nigerian Navy
Nigerian Navy Active 1956 -- present Country Nigeria Type Navy Part of Ministry of Defence Nigerian Armed Forces Motto (s) ``Onward Together ''Fleet 2
amphibious tank landing ships 3 frigates 2 offshore patrol vessels 2 minesweepers 9 fast patrol boats 4 patrol cutters 4 corvettes 16 inshore patrol crafts
Engagements Nigerian Civil War First Liberian Civil War Sierra Leone Civil War Conflict in the Niger Delta Boko Haram insurgency Northern Mali War Invasion of
the Gambia Website http://www.navy.mil.ng/ Commanders Commander - in - Chief President Muhammadu Buhari Chief of Naval Staff Vice Admiral Ibok - Ete Ekwe Ibas
Insignia Naval Ensign Naval Ensign (1960 - 1998) Aircraft flown Attack Lynx Reconnaissance Aerostar Trainer AgustaWestland AW109
</item 35>

<item 36>
Aircraft carrier
Modern navies that operate such aircraft carriers treat them as the capital ship of the fleet, a role previously held by the battleship. This change took place
during World War II in response to air power becoming a significant factor in warfare, driven by the superior range, flexibility and effectiveness of
carrier-launched aircraft. Following the war, carrier operations continued to increase in size and importance. Supercarriers, displacing 75,000 tonnes or
greater, have become the pinnacle of carrier development. Some are powered by nuclear reactors and form the core of a fleet designed to operate far from home.
Amphibious assault ships, such as USS Tarawa and HMS Ocean, serve the purpose of carrying and landing Marines, and operate a large contingent of helicopters for
that purpose. Also known as "commando carriers" or "helicopter carriers", many have the capability to operate VSTOL aircraft.
</item 36>

<item 37>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 37>

<item 38>
USS Macdonough (DD-351)
The third USS "Macdonough" (DD-351) was a "Farragut"-class destroyer in the United States Navy during World War II. She was named for Thomas Macdonough.
</item 38>

<item 39>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 39>

<item 40>
USS Sanderling (AM-37)
USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 40>

<item 41>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 41>

<item 42>
HMS Bristol (D23)
HMS "Bristol" (D23) is a Type 82 destroyer, the only vessel of her class to be built for the Royal Navy. Originally intended as the first of a class of large
destroyers to escort the CVA-01 aircraft carriers projected to come into service in the early 1970s, "Bristol" turned out to be a unique ship: the rest of the
class were cancelled with the CVA-01 carriers in the 1966 Strategic Defence Review. Following a long career which included the Falklands War, she was converted
into a training ship in 1987 and continues to serve in that role. HMS "Bristol" is named after the English city of Bristol.
</item 42>

<item 43>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 43>

<item 44>
Denel 35mm Dual Purpose Gun
The Denel 35mm Dual Purpose Gun (35DPG) is a close-in weapon system (CIWS) for warships built in South Africa by Denel Land Systems. It is currently in service
on the Valour class frigates of the South African Navy.
</item 44>

<item 45>
Aircraft carrier
The British Royal Navy is constructing two new larger STOVL aircraft carriers, the Queen Elizabeth class, to replace the three Invincible-class carriers. The
ships will be named HMS Queen Elizabeth and HMS Prince of Wales. They will be able to operate up to 40 aircraft in peace time with a tailored group of up to 50,
and will have a displacement of 70,600 tonnes. The ships are due to become operational from 2020. Their primary aircraft complement will be made up of F-35B
Lightning IIs, and their ship's company will number around 680 with the total complement rising to about 1,600 when the air group is embarked. Defensive weapons
will include the Phalanx Close-In Weapons System for anti-aircraft and anti-missile defence; also 30 mm Automated Small Calibre Guns and miniguns for use
against fast attack craft. The two ships will be the largest warships ever built for the Royal Navy.
</item 45>

<item 46>
Walrus-class submarine
The "Walrus"-class submarine is the only submarine class currently in operation in the Royal Netherlands Navy. The boats have been in service since 1990 and are
all named after sea mammals.
</item 46>

<item 47>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 47>

<item 48>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 48>

<item 49>
Finnish coastal defence ship Ilmarinen
Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan
shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the
Navy from 1 May 1933 until her demise on 13 September 1941.
</item 49>

<item 50>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 50>
=== END ITEM id=2999027f246de1be ===

=== ITEM id=0240d911d7a94445 ===
Gold sentences and facts:
Sentence 0: President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and continued to occupy Cuba.
  Fact 0.0: President McKinley signed a joint Congressional resolution on April 20, 1898.
  Fact 0.1: The joint Congressional resolution demanded Spanish withdrawal.
  Fact 0.2: The joint Congressional resolution authorized the President to use military force to help Cuba gain independence.
  Fact 0.3: Spain severed diplomatic relations with the United States on April 21.
  Fact 0.4: On April 21, the U.S. Navy began a blockade of Cuba.
  Fact 0.5: On April 23, Spain stated that it would declare war if the US forces invaded its territory.
  Fact 0.6: On April 25, the U.S. Congress declared that a state of war between the U.S. and Spain had de facto existed since April 21.
  Fact 0.7: The de facto state of war dated from the day the blockade of Cuba had begun.
  Fact 0.8: The United States sent an ultimatum to Spain demanding that it surrender control of Cuba.
  Fact 0.9: Because Spain did not reply soon enough, the United States assumed Spain had ignored the ultimatum.
  Fact 0.10: The United States continued to occupy Cuba.
Sentence 1: Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one season, which has 104 episodes of 2 minutes each.
  Fact 1.0: Glumpers is a CG animated television series by Motion Pictures, S.A. (Spain).
  Fact 1.1: Glumpers was co-produced with Televisió de Catalunya.
  Fact 1.2: The Glumpers series currently consists of one season.
  Fact 1.3: The season of Glumpers has 104 episodes.
  Fact 1.4: Each Glumpers episode is 2 minutes long.

Retrieved items:
<item 1>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War. ''However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 1>

<item 2>
Spanish–American War
President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain
independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a
blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a
state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to
Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and
continued to occupy Cuba.
</item 2>

<item 3>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War ''. However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 3>

<item 4>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 4>

<item 5>
Article One of the United States Constitution
Congress has several powers related to war and the armed forces. Under the War Powers Clause, only Congress may declare war, but in several cases it has,
without declaring war, granted the President the authority to engage in military conflicts. Five wars have been declared in United States' history: the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I and World War II. Some historians argue that the legal doctrines and legislation
passed during the operations against Pancho Villa constitute a sixth declaration of war. Congress may grant letters of marque and reprisal. Congress may
establish and support the armed forces, but no appropriation made for the support of the army may be used for more than two years. This provision was inserted
because the Framers feared the establishment of a standing army, beyond civilian control, during peacetime. Congress may regulate or call forth the state
militias, but the states retain the authority to appoint officers and train personnel. Congress also has exclusive power to make rules and regulations governing
the land and naval forces. Although the executive branch and the Pentagon have asserted an ever - increasing measure of involvement in this process, the U.S.
</item 5>

<item 6>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 6>

<item 7>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 7>

<item 8>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 8>

<item 9>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 9>

<item 10>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 10>

<item 11>
Chihuahua (state)
The United States Congress declared war on Mexico on May 13, 1846 after only having a few hours to debate. Although President José Mariano Paredes's issuance of
a manifesto on May 23 is sometimes considered the declaration of war, Mexico officially declared war by Congress on July 7. After the American invasion of New
Mexico, Chihuahua sent 12,000 men led by Colonel Vidal to the border to stop the American military advance into the state. The Mexican forces being impatient to
confront the American forces passed beyond El Paso del Norte about 20 miles (32 km) north along the Rio Grande. The first battle that Chihuahua fought was the
battle of El Bracito; the Mexican forces consisting of 500 cavalry and 70 infantry confronted a force of 1,100–1,200 Americans on December 25, 1846. The battle
ended badly by the Mexican forces that were then forced to retreat back into the state of Chihuahua. By December 27, 1846, the American forces occupied El Paso
Del Norte. General Doniphan maintained camp in El Paso Del Norte awaiting supplies and artillery which he received in February 1847.
</item 11>

<item 12>
Glumpers
Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one
season, which has 104 episodes of 2 minutes each.
</item 12>

<item 13>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 13>

<item 14>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 14>

<item 15>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 15>

<item 16>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 16>

<item 17>
September 11 attacks
At 9:42 am, the Federal Aviation Administration (FAA) grounded all civilian aircraft within the continental U.S., and civilian aircraft already in flight were
told to land immediately. All international civilian aircraft were either turned back or redirected to airports in Canada or Mexico, and were banned from
landing on United States territory for three days. The attacks created widespread confusion among news organizations and air traffic controllers. Among the
unconfirmed and often contradictory news reports aired throughout the day, one of the most prevalent said a car bomb had been detonated at the U.S. State
Department's headquarters in Washington, D.C. Another jet—Delta Air Lines Flight 1989—was suspected of having been hijacked, but the aircraft responded to
controllers and landed safely in Cleveland, Ohio.In an April 2002 interview, Khalid Sheikh Mohammed and Ramzi bin al-Shibh, who are believed to have organized
the attacks, said Flight 93's intended target was the United States Capitol, not the White House.
</item 17>

<item 18>
Patriot Day
A bill to make September 11 a national day of mourning was introduced in the U.S. House on October 25, 2001, by Rep. Vito Fossella (R - NY) with 22 co-sponsors,
among them 11 Democrats and 11 Republicans. The bill requested that the President designate September 11 of each year as Patriot Day. Joint Resolution 71 passed
the House by a vote of 407 -- 0, with 25 members not voting. The bill passed the Senate unanimously on November 30. President Bush signed the resolution into
law on December 18 as Pub. L. 107 -- 89. On September 4, 2002, President Bush used the authority of the resolution to proclaim September 11, 2002, as the first
Patriot Day.
</item 18>

<item 19>
Separation of powers under the United States Constitution
The president is the civilian Commander in Chief of the Army and Navy of the United States. He has the authority to command them to take appropriate military
action in the event of a sudden crisis. However, only the Congress is explicitly granted the power to declare war per se, as well as to raise, fund and maintain
the armed forces. Congress also has the duty and authority to prescribe the laws and regulations under which the armed forces operate, such as the Uniform Code
of Military Justice, and requires that all Generals and Admirals appointed by the president be confirmed by a majority vote of the Senate before they can assume
their office.
</item 19>

<item 20>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 20>
=== END ITEM id=0240d911d7a94445 ===

=== ITEM id=50ce2414a2474201 ===
Gold sentences and facts:
Sentence 0: The Yankees upset the heavily - favored Cleveland Indians 3 -- 2 in the ALDS to advance. This is the Yankees' 16th appearance in the ALCS, and their second as a Wild Card. Their last ALCS appearance came in the 2012 American League Championship Series where they got swept by the Detroit Tigers. They had won in eleven of their previous fifteen appearances. This is the sixth straight year in which an AL East team has made it to the ALCS.
  Fact 0.0: The Yankees upset the heavily-favored Cleveland Indians 3-2 in the ALDS to advance.
  Fact 0.1: This is the Yankees' 16th appearance in the ALCS.
  Fact 0.2: This is the Yankees' second appearance in the ALCS as a Wild Card.
  Fact 0.3: The Yankees' last ALCS appearance came in the 2012 American League Championship Series.
  Fact 0.4: In the 2012 ALCS, the Yankees were swept by the Detroit Tigers.
  Fact 0.5: The Yankees had won in eleven of their previous fifteen ALCS appearances.
  Fact 0.6: This is the sixth straight year in which an AL East team has made it to the ALCS.
Sentence 1: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 1.0: MVP voting takes place before the postseason.
  Fact 1.1: MVP voting results are not announced until after the World Series.
  Fact 1.2: The BBWAA began MVP polling in 1938 by polling three writers in each league city.
  Fact 1.3: The BBWAA reduced its MVP polling to two writers per league city in 1961.
  Fact 1.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 1.5: The BBWAA leaves the judgment of 'most valuable' to individual voters.
Sentence 2: During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
  Fact 2.0: During the off-season, the Yankees retooled their roster with several star free agent acquisitions.
  Fact 2.1: The Yankees' off-season free agent acquisitions included CC Sabathia, Mark Teixeira, and A.J. Burnett.
  Fact 2.2: At the beginning of the 2009 season, the Yankees opened the new Yankee Stadium.
  Fact 2.3: The new Yankee Stadium is located just a block north on River Avenue from the Yankees' former home.
  Fact 2.4: The Yankees set a major league record by playing error-free ball for 18 consecutive games from May 14 to June 1, 2009.
  Fact 2.5: The Yankees finished first in the AL East.
  Fact 2.6: In the ALDS, the Yankees defeated the Twins in a sweep.
  Fact 2.7: In the ALCS, the Yankees defeated the Angels in six games.
  Fact 2.8: The Yankees defeated the defending champions, the Philadelphia Phillies, in Game 6 of the World Series 7-3.
  Fact 2.9: The Yankees won the 2009 World Series 4-2 over the Philadelphia Phillies.
  Fact 2.10: The 2009 World Series title was the Yankees' 27th World Series title.

Retrieved items:
<item 1>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 1>

<item 2>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 2>

<item 3>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 3>

<item 4>
2017 American League Championship Series
The Yankees upset the heavily - favored Cleveland Indians 3 -- 2 in the ALDS to advance. This is the Yankees' 16th appearance in the ALCS, and their second as a
Wild Card. Their last ALCS appearance came in the 2012 American League Championship Series where they got swept by the Detroit Tigers. They had won in eleven of
their previous fifteen appearances. This is the sixth straight year in which an AL East team has made it to the ALCS.
</item 4>

<item 5>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 5>

<item 6>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 6>

<item 7>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 7>

<item 8>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 8>

<item 9>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 9>

<item 10>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 10>

<item 11>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 11>

<item 12>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 12>

<item 13>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 13>

<item 14>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 14>

<item 15>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 15>

<item 16>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 16>

<item 17>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 17>

<item 18>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 18>

<item 19>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 19>

<item 20>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 20>
=== END ITEM id=50ce2414a2474201 ===
