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

This file has 2 items.

=== ITEM id=00d6a45c698bd56e ===
Gold sentences and facts:
Sentence 0: When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen the air-defences of the city. They remained there for the rest of the war.
  Fact 0.0: When the Winter War broke out, the Finnish Navy moved to occupy the de-militarized Åland Islands.
  Fact 0.1: When the Winter War broke out, the Finnish Navy moved to protect merchant shipping.
  Fact 0.2: In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto.
  Fact 0.3: At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage.
  Fact 0.4: Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed.
  Fact 0.5: In December 1939 the ice became so thick that only the ice-breakers could still move.
  Fact 0.6: The two coastal defence ships were moved to the harbour in Turku.
  Fact 0.7: The two coastal defence ships were used to strengthen the air-defences of Turku.
  Fact 0.8: The two coastal defence ships remained in Turku for the rest of the war.
Sentence 1: The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five vessels.
  Fact 1.0: The R-class patrol boats were a class of Finnish patrol boats, originally constructed as coastal minesweepers.
  Fact 1.1: The R-class boats were modified into patrol boats by the end of the 1960s.
  Fact 1.2: The R-class boats were transferred to the Patrol Flotilla and later to the 7th Missile Flotilla.
  Fact 1.3: The R-class boats were used for sea patrol and as anti-submarine warfare vessels.
  Fact 1.4: The R-class boats were stricken from the Finnish Navy list in the 1990s.
  Fact 1.5: The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger.
  Fact 1.6: The three later vessels are sometimes referred to as the Rihtniemi and "Ruissalo" classes.
  Fact 1.7: The Finnish Navy used the designation R class for all five vessels.

Retrieved items:
<item 1>
Battle of the Atlantic
The Battle of the Atlantic was the longest continuous military campaign in World War II, running from 1939 to the defeat of Nazi Germany in 1945, and was a
major part of the Naval history of World War II. At its core was the Allied naval blockade of Germany, announced the day after the declaration of war, and
Germany's subsequent counter-blockade. It was at its height from mid-1940 through to the end of 1943.
</item 1>

<item 2>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 2>

<item 3>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 3>

<item 4>
HMS Bristol (D23)
HMS "Bristol" (D23) is a Type 82 destroyer, the only vessel of her class to be built for the Royal Navy. Originally intended as the first of a class of large
destroyers to escort the CVA-01 aircraft carriers projected to come into service in the early 1970s, "Bristol" turned out to be a unique ship: the rest of the
class were cancelled with the CVA-01 carriers in the 1966 Strategic Defence Review. Following a long career which included the Falklands War, she was converted
into a training ship in 1987 and continues to serve in that role. HMS "Bristol" is named after the English city of Bristol.
</item 4>

<item 5>
Warrior-class ironclad
The "Warrior"-class ironclads were a class of two warships built for the Royal Navy between 1859 and 1862, the first ocean-going ironclads with iron hulls ever
constructed. The ships were designed as armoured frigates in response to an invasion scare sparked by the launch of the and her three sisters in 1858. They were
initially armed with a mix of rifled breech-loading and muzzle-loading smoothbore guns, but the Armstrong breech-loading guns proved unreliable and were
ultimately withdrawn from service.
</item 5>

<item 6>
BTR-4
The BTR-4 "Bucephalus" (BTR; / Bronetransporter, literally Armoured Transporter) is an amphibious 8x8 wheeled armoured personnel carrier (APC) designed in
Ukraine by the Kharkiv Morozov Machine Building Design Bureau (SOE KMDB) as a private venture. The prototype, which was designed as a private venture, was
unveiled at the Aviasvit 2006 exhibition held in Ukraine in June 2006. It is currently operated by Iraq, Kazakhstan, Nigeria, and Ukraine, with up to 500
vehicles produced for all operators. It is availible in multiple different configurations, including but not limited to an ambulance, armoured recovery vehicle,
and infantry support version. They have seen action in both the War in Donbass, and the capture of Jurf Al Nasr from ISIL.
</item 6>

<item 7>
HMS Victory
Once the ship's frame had been built, it was normal to cover it up and leave it for several months to allow the wood to dry out or ``season ''. The end of the
Seven Years' War meant that Victory remained in this condition for nearly three years, which helped her subsequent longevity. Work restarted in autumn 1763 and
she was launched on 7 May 1765, having cost £63,176 and 3 shillings, the equivalent of £7.79 million today. Around 6,000 trees were used in her construction, of
which 90% were oak and the remainder elm, pine and fir, together with a small quantity of lignum vitae.
</item 7>

<item 8>
German submarine U-109 (1940)
The German submarine "U-109" was a Type IXB U-boat of Nazi Germany's "Kriegsmarine" that operated during World War II. She conducted nine war-patrols, sinking
12 ships and damaging one. All but one of these successes were during the six patrols she carried out under the command of the U-boat ace, Heinrich Bleichrodt.
</item 8>

<item 9>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 9>

<item 10>
Racer-class sloop
The "Racer"-class sloop was an 11-gun wooden screw sloop class of five ships built for the Royal Navy between 1855 and 1860.
</item 10>

<item 11>
Walrus-class submarine
The "Walrus"-class submarine is the only submarine class currently in operation in the Royal Netherlands Navy. The boats have been in service since 1990 and are
all named after sea mammals.
</item 11>

<item 12>
HMAS Grantala
HMAS "Grantala was a hospital ship operated by the Royal Australian Navy (RAN) during World War I. She was launched in 1903 by Armstrong Whitworth Company for
the Adelaide Steamship Company. The ship operated in Australian waters from 1903, and was requisitioned by the RAN on 7 August 1914. She was returned to her
owners in 1915, then was sold and renamed Figuig". The ship was scrapped in 1934.
</item 12>

<item 13>
Finnish coastal defence ship Ilmarinen
Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan
shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the
Navy from 1 May 1933 until her demise on 13 September 1941.
</item 13>

<item 14>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 14>

<item 15>
Cecil Noble
He was 23 years old, and an Acting Corporal in the 2nd Battalion, The Rifle Brigade (Prince Consort's Own), British Army during the First World War when the
following deed took place for which he was awarded the Victoria Cross.
</item 15>

<item 16>
Paul Bader
Paul Bader (20 July 1883 – 28 February 1971) was a "General der Artillerie" (lieutenant general) of the Wehrmacht during World War II who commanded the 2nd
Motorized Infantry Division in the invasions of Poland and France then served as a corps commander and as Military Commander in Serbia. During his time in
occupied Yugoslavia troops under his command engaged in several major anti-Partisan operations, within both the Territory of the Military Commander in Serbia
and in the Independent State of Croatia.
</item 16>

<item 17>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 17>

<item 18>
USS Kilty (DD-137)
USS "Kilty" (DD–137) was a "Wickes"-class destroyer in the United States Navy. She was the first ship named for Admiral Augustus Kilty.
</item 18>

<item 19>
SM UB-27
SM "UB-27" was a German Type UB II submarine or U-boat in the German Imperial Navy () during World War I. The U-boat was ordered on 30 April 1915 and launched
on 10 February 1916. She was commissioned into the German Imperial Navy on 23 February 1916 as SM "UB-27". "UB-27" sank 11 ships in 17 patrols for a total of .
</item 19>

<item 20>
John Kerry
During the night of December 2 and early morning of December 3, 1968, Kerry was in charge of a small boat operating near a peninsula north of Cam Ranh Bay
together with a Swift boat (PCF-60). According to Kerry and the two crewmen who accompanied him that night, Patrick Runyon and William Zaladonis, they surprised
a group of Vietnamese men unloading sampans at a river crossing, who began running and failed to obey an order to stop. As the men fled, Kerry and his crew
opened fire on the sampans and destroyed them, then rapidly left. During this encounter, Kerry received a shrapnel wound in the left arm above the elbow. It was
for this injury that Kerry received his first Purple Heart Medal.
</item 20>

<item 21>
Pre-dreadnought battleship
Japan, importing most of its guns from Britain, used 12-inch guns. The United States used both 12-inch (305 mm) and 13-inch (330 mm) guns for most of the 1890s
until the Maine class (not to be confused with the earlier Maine of Spanish–American War notoriety), laid down in 1899, after which the 12-inch gun was
universal. The Russians used both 12 and 10-inch (254 mm) as their main armament; the Petropavlovsk class, Retvizan, Tsesarevich, and Borodino class had 12-inch
(305 mm) main batteries while the Peresvet class  mounted 10-inch (254 mm) guns. The first German pre-dreadnought class used an 11-inch (279 mm) gun but
decreased to a 9.4-inch (239 mm) gun for the two following classes and returned to 11-inch guns with the Braunschweig class.
</item 21>

<item 22>
List of destroyer classes of the Royal Navy
This is a list of destroyer classes of the Royal Navy of the United Kingdom, organised chronologically by entry into service.
</item 22>

<item 23>
SM UB-17
SM "UB-17" was a German Type UB I submarine or U-boat in the German Imperial Navy () during World War I. The submarine disappeared during a patrol in March
1918.
</item 23>

<item 24>
Royal Dublin Fusiliers
The Royal Dublin Fusiliers was an Irish infantry Regiment of the British Army created in 1881, one of eight Irish regiments raised and garrisoned in Ireland,
with its home depot in Naas. The Regiment was created by the amalgamation of two British Army regiments in India, the Royal Bombay Fusiliers and Royal Madras
Fusiliers, with Dublin and Kildare militia units as part of the Childers Reforms that created larger regiments and linked them with "Regimental Districts". Both
regular battalions of the Regiment fought in the Second Boer War. In the First World War, a further six battalions were raised and the regiment saw action on
the Western Front, the Mediterranean, and the Middle East. In the course of the war three Victoria Cross were awarded.
</item 24>

<item 25>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 25>

<item 26>
USS Sanderling (AM-37)
USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 26>

<item 27>
Mississippi-class battleship
The first several years of the 20th century were a period of confusion and transition in US naval strategy, tactics, and ship design. The "Mississippi" class,
along with the preceding , were designed based on lessons learned in the Spanish–American War, but while they were under construction, the Russo-Japanese War,
war games, and experimentation demonstrated new priorities and concepts which would influence future designs. This was also a period where rapid development of
techniques and training in the use of large guns made the inclusion of rapid-fire intermediate and secondary weapons unnecessary. Future US designs would reduce
the confusing array of guns sizes in predreadnought battleships and rely on one gun size for the main armament, the "all-big-gun" concept, along with many small
guns of a uniform caliber to combat small vessels in close proximity.
</item 27>

<item 28>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 28>

<item 29>
Hans Jenisch
Hans Jenisch (19 October 1913 – 29 April 1982) was a "Kapitänleutnant" in Nazi Germany's "Kriegsmarine" during World War II and a "Kapitän zur See" in West
Germany's "Bundesmarine". He commanded the Type VIIA U-boat , sinking seventeen ships on seven patrols, for a total of of Allied shipping, to become the 26th
highest scoring U-boat ace of World War II.
</item 29>

<item 30>
Nigerian Navy
Nigerian Navy Active 1956 -- present Country Nigeria Type Navy Part of Ministry of Defence Nigerian Armed Forces Motto (s) ``Onward Together ''Fleet 2
amphibious tank landing ships 3 frigates 2 offshore patrol vessels 2 minesweepers 9 fast patrol boats 4 patrol cutters 4 corvettes 16 inshore patrol crafts
Engagements Nigerian Civil War First Liberian Civil War Sierra Leone Civil War Conflict in the Niger Delta Boko Haram insurgency Northern Mali War Invasion of
the Gambia Website http://www.navy.mil.ng/ Commanders Commander - in - Chief President Muhammadu Buhari Chief of Naval Staff Vice Admiral Ibok - Ete Ekwe Ibas
Insignia Naval Ensign Naval Ensign (1960 - 1998) Aircraft flown Attack Lynx Reconnaissance Aerostar Trainer AgustaWestland AW109
</item 30>

<item 31>
Battle of the Atlantic
As an island nation, the United Kingdom was highly dependent on imported goods. Britain required more than a million tons of imported material per week in order
to be able to survive and fight. In essence, the Battle of the Atlantic was a tonnage war: the Allied struggle to supply Britain and the Axis attempt to stem
the flow of merchant shipping that enabled Britain to keep fighting. From 1942 onwards, the Axis also sought to prevent the build - up of Allied supplies and
equipment in the British Isles in preparation for the invasion of occupied Europe. The defeat of the U-boat threat was a pre-requisite for pushing back the
Axis. The outcome of the battle was a strategic victory for the Allies -- the German blockade failed -- but at great cost: 3,500 merchant ships and 175 warships
were sunk in the Atlantic for the loss of 783 U-boats (the majority being Type VII submarines) and 47 German surface warships, including 4 battleships
(Scharnhorst, Bismarck, Gneisenau, and Tirpitz), 9 cruisers, 7 raiders, and 27 destroyers.
</item 31>

<item 32>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 32>

<item 33>
USS Watts (DD-567)
USS "Watts" (DD-567) was a "Fletcher"-class destroyer of the United States Navy. It was named for Captain John Watts ("ca."1778–1823), who fought French
privateers during the Quasi-War with France.
</item 33>

<item 34>
Robert Walmsley
Robert Walmsley was born in Aberdeen, Scotland, on 1 February 1941 and was educated at Fettes College in Edinburgh. He joined the Royal Navy as a Dartmouth
Cadet in 1958, and went on to read Mechanical Sciences at Queens' College, Cambridge, before taking up a range of seagoing appointments, mainly in submarines,
developing an expertise in nuclear propulsion. During his naval career he was at times Chairman of the Naval Nuclear Technical Safety Panel and Director
General, Submarines. For three years, he was the Assistant Chief of the Defence Staff for Communications, Command, Control and Information Systems. His final
naval appointment (in 1994) was as Controller of the Navy and member of the Navy Board as a vice admiral. He was appointed a Knight Commander of the Order of
the Bath in 1995.
</item 34>

<item 35>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 35>

<item 36>
SS.11
During the Arab-Israeli War of 1967, the Israeli Army was equipped with a large number of SS.11s supplied by France. SS.11 saw action in 1967 during Six-Day
War, for instance during the battle of Abu-Ageila.
</item 36>

<item 37>
Bustamante-class destroyer
The "Bustamante" class was a class of three destroyers of the Spanish Navy. They were built in Spain to a British design completing between 1914 and 1916. They
served until 1930–1932. The "Bustamante" class saw little service, spent mostly in a training squadron and patrolling the coasts of Spain. Compared to
contemporary foreign designs, the "Bustamante" class was considered outclassed, with poor armament and a lack of speed.
</item 37>

<item 38>
Saving Private Ryan
In the present day, an elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his
knees overcome with emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion.
They suffer heavy losses in assaulting German positions defended by artillery and machine guns. Captain John H. Miller of the 2nd Ranger Battalion assembles a
group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier is face down in the bloody surf; his pack
is stenciled Ryan, S.
</item 38>

<item 39>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 39>

<item 40>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 40>

<item 41>
USS Venus (AK-135)
USS "Venus" (AK-135) was a in the service of the United States Navy in World War II. Originally liberty ship SS "William Williams", named after William
Williams, a signer of the Declaration of Independence, it was taken over by the Navy after being damaged in a torpedo attack and renamed after the planet Venus.
It was the only ship of the Navy to bear this name.
</item 41>

<item 42>
USS Catbird (AM-68)
USS "Catbird" (AM-68) was the lead ship of her class of two naval trawlers, which were operated as minesweepers by the United States Navy during World War II.
</item 42>

<item 43>
USS Severn (1867)
The first USS "Severn" was a wooden screw sloop of war in commission in the United States Navy from 1869 to 1871. She was named for Severn River in Maryland.
</item 43>

<item 44>
HMAS Doomba
HMAS "Doomba was a Royal Australian Navy (RAN) warship of World War II. Built for the Royal Navy around the end of World War I as the Hunt-class minesweeper HMS
"Wexford, the ship only saw two years of service before she was decommissioned in 1921 and sold to the Doomba Shipping Company. The vessel was renamed SS
"Doomba", converted into a passenger ship, and operated in the waters around Brisbane until 1939, when she was requisitioned by the RAN for wartime service.
Serving first as an auxiliary minehunter, then an auxiliary anti-submarine vessel, HMAS "Doomba" was purchased outright by the RAN in 1940, and served until
early 1946, when she was sold and converted into a linseed oil lighter. "Doomba" was scuttled off Dee Why, New South Wales in 1976.
</item 44>

<item 45>
USS Kane (DD-235)
USS "Kane" (DD-235/APD-18) was a "Clemson"-class destroyer in the United States Navy during World War II. She was the first ship named for Elisha Kent Kane.
</item 45>

<item 46>
HMS Buzzard (1887)
HMS "Buzzard" was a "Nymphe"-class composite screw sloop and the fourth ship of the Royal Navy to bear the name.
</item 46>

<item 47>
R-class patrol boat
The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of
the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare
vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the
vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five
vessels.
</item 47>

<item 48>
USS Brownson (DD-868)
USS "Brownson" (DD-868), a "Gearing"-class destroyer, was the second ship of the United States Navy to be named for Rear Admiral Willard H. Brownson, USN
(1845–1935).
</item 48>

<item 49>
Kearsarge-class battleship
The "Kearsarge"-class battleships were two pre-dreadnought battleships built for the United States Navy at the beginning of the 20th century. They were designed
to be used for coastal defense. Both of the ships, and , were authorized in 1895 and commissioned in 1900. Neither ship participated in a major battle, although
they participated in the Great White Fleet, the oldest ships on the cruise. "Kentucky" was decommissioned in 1920 and sold for scrap in 1923. "Kearsarge" was
also decommissioned in 1920, although it was then converted into a crane ship, and served in that capacity until scrapping in 1955.
</item 49>

<item 50>
German submarine U-326
German submarine "U-326" was a Type VIIC/41 U-boat of Nazi Germany's "Kriegsmarine" during World War II. While she carried out one patrol U-326 failed to sink
or damage any ships. The boat was sunk in May 1945 in the Bay of Biscay by an American aircraft.
</item 50>

<item 51>
USS Reliable (SP-352)
USS "Reliable" (SP-352) was a boat or ship which the United States Navy at least considered for service during World War I. Although she received the section
patrol number 352, no record of her characteristics or service have been found.
</item 51>

<item 52>
Aircraft carrier
Modern navies that operate such aircraft carriers treat them as the capital ship of the fleet, a role previously held by the battleship. This change took place
during World War II in response to air power becoming a significant factor in warfare, driven by the superior range, flexibility and effectiveness of
carrier-launched aircraft. Following the war, carrier operations continued to increase in size and importance. Supercarriers, displacing 75,000 tonnes or
greater, have become the pinnacle of carrier development. Some are powered by nuclear reactors and form the core of a fleet designed to operate far from home.
Amphibious assault ships, such as USS Tarawa and HMS Ocean, serve the purpose of carrying and landing Marines, and operate a large contingent of helicopters for
that purpose. Also known as "commando carriers" or "helicopter carriers", many have the capability to operate VSTOL aircraft.
</item 52>

<item 53>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 53>

<item 54>
List of destroyer classes of the United States Navy
The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer
leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the
1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah
of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
</item 54>

<item 55>
PT boat
A PT boat (short for Patrol Torpedo boat) was a torpedo - armed fast attack craft used by the United States Navy in World War II. It was small, fast, and
inexpensive to build, valued for its maneuverability and speed but hampered at the beginning of the war by ineffective torpedoes, limited armament, and
comparatively fragile construction that limited some of the variants to coastal waters.
</item 55>

<item 56>
Police
With the initial investment of £4,200, the new trial force of the Thames River Police began with about 50 men charged with policing 33,000 workers in the river
trades, of whom Colquhoun claimed 11,000 were known criminals and "on the game." The force was a success after its first year, and his men had "established
their worth by saving £122,000 worth of cargo and by the rescuing of several lives." Word of this success spread quickly, and the government passed the Marine
Police Bill on 28 July 1800, transforming it from a private to public police agency; now the oldest police force in the world. Colquhoun published a book on the
experiment, The Commerce and Policing of the River Thames. It found receptive audiences far outside London, and inspired similar forces in other cities,
notably, New York City, Dublin, and Sydney.
</item 56>

<item 57>
BL 18-inch Mk I naval gun
The BL 18-inch Mk I naval gun was a breech-loading naval gun used by the Royal Navy during World War I. It was the largest and heaviest gun ever used by the
British. Only the Second-World-War Japanese 40 cm/45 Type 94 had a larger calibre, , but the British shell was heavier. The gun was a scaled-up version of the
BL 15 inch Mk I naval gun and was developed to equip the "large light cruiser" (a form of battlecruiser) . Three guns were built, but they did not see combat
with "Furious", before they were removed from her and transferred to the s and for coast bombardment duties. Only 85 rounds were fired in combat operations
before the war ended. All three were removed from service in 1920 and served as proving guns for cordite tests. Two were scrapped in 1933 and the last one
survived until it was scrapped in 1947.
</item 57>

<item 58>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 58>

<item 59>
USS Tarawa (CV-40)
USS "Tarawa" (CV/CVA/CVS-40, AVT-12) was one of 24 s built during and shortly after World War II for the United States Navy. The ship was the first US Navy ship
to bear the name, and was named for the bloody 1943 Battle of Tarawa. "Tarawa" was commissioned in December 1945, too late to serve in World War II. After
serving a short time in the Far East, she was decommissioned in 1949. She was soon recommissioned after the Korean War began, serving in the Atlantic as a
replacement for carriers sent to Korea. In the early 1950s, she was redesignated an attack carrier (CVA) and then an antisubmarine warfare carrier (CVS). Except
for one tour in the Far East, she spent her entire second career operating in the Atlantic and Caribbean. Consequently, "Tarawa" was the only ship of her class
to never see combat action.
</item 59>

<item 60>
USS Clara Dolsen (1862)
USS "Clara Dolsen" (1862) was a large steamer captured by the Union Navy during the American Civil War. She served the Union Navy in river operations and as an
"receiving ship" auxiliary.
</item 60>

<item 61>
Battle of the Atlantic
Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73
were scuttled by their crews before the end of the war for various causes.
</item 61>

<item 62>
USS Macdonough (DD-351)
The third USS "Macdonough" (DD-351) was a "Farragut"-class destroyer in the United States Navy during World War II. She was named for Thomas Macdonough.
</item 62>

<item 63>
USS Dextrous (AM-341)
USS "Dextrous" (AM-341) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 63>

<item 64>
John William Sayer
He was 38 years old, and a Lance Corporal in the 8th Battalion, The Queen's (Royal West Surrey Regiment), British Army during the First World War when the
following deed took place for which he was awarded the VC.
</item 64>

<item 65>
HMS Laforey (G99)
HMS "Laforey" was a L-class destroyer of the Royal Navy. She was commissioned in and served during the Second World War, and was torpedoed and sunk by a U-boat
in 1944. She had been adopted by the civil community of Northampton in November 1941.
</item 65>

<item 66>
Battle of the Dalmatian Channels
The Battle of the Dalmatian Channels was a three-day confrontation between three tactical groups of Yugoslav Navy ships and coastal artillery, and a detachment
of naval commandos of the Croatian Navy fought on 14–16 November 1991 during the Croatian War of Independence. On 14 November, the commandos torpedoed the
"Mirna"-class patrol boat PČ-176 "Mukos" close to the island of Brač in the Split Channel of the Adriatic Sea, prompting a Yugoslav naval bombardment of Brač
and Šolta Island the same day. The drifting "Mukos" was salvaged by Croatian civilian boats and was beached at Nečujam bay.
</item 66>

<item 67>
Charles Edmund Nugent
Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars and, when William Cornwallis
assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars. He never commanded any fleet or
naval station but did rise to the highest rank in the Navy.
</item 67>

<item 68>
Taisto-class motor torpedo boat
In 1943, the Finnish Navy was in great need for new motor torpedo boats and the Finnish ship designer Jarl Linblom studied the Finnish Navy's Italian-designed
motor torpedo boats and improved the design. The improved hull design gave them better seaworthiness and the boats could reach up to without armament. Six were
manufactured at "Turun Veneveistämö" during the war, and called the "Taisto class".
</item 68>

<item 69>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 69>

<item 70>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 70>

<item 71>
Finnish coastal defence ship Väinämöinen
Väinämöinen was a Finnish coastal defence ship, the sister ship of the Finnish Navy's flagship and also the first ship of her class. She was built at the
Crichton-Vulcan shipyard in Turku and was launched in 1932. Following the end of the Continuation War, "Väinämöinen" was handed over to the Soviet Union as war
reparations and renamed Vyborg. The ship remained in Soviet hands until her scrapping in 1966.
</item 71>

<item 72>
USS Jarvis (DD-799)
Clearing Norfolk 5 January 1955, Jarvis sailed to the West Coast, arriving Long Beach 26 January. After training off the California Coast, she departed 21 April
on the first of five post-Korean War deployments to the Far East. As a unit of the powerful and versatile 7th Fleet, she ranged the Western Pacific from Japan
to the Philippines, ever alert to insure peace in the unsettled Far East. While on her 1955 deployment to the Far East, she supported the evacuation of
thousands of refugees from North to South Vietnam during Operation Passage to Freedom. During all her deployments she conducted patrols in the Formosa Strait to
help stabilize the Nationalist-Communist struggle and prevent the invasion of Formosa from the mainland. In 1958 she provided valuable assistance for the
Chinese Nationalists during the threatened Communist invasion of Quemoy and Matsu.
</item 72>

<item 73>
Denel 35mm Dual Purpose Gun
The Denel 35mm Dual Purpose Gun (35DPG) is a close-in weapon system (CIWS) for warships built in South Africa by Denel Land Systems. It is currently in service
on the Valour class frigates of the South African Navy.
</item 73>

<item 74>
USS Goff (DD-247)
USS "Goff" (DD-247) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Secretary of the Navy Nathan Goff, Jr.
</item 74>

<item 75>
GNR Class C1 (small boiler)
The Great Northern Railway (GNR) Small Boiler Class C1 is a class of steam locomotive, the first 4-4-2 or Atlantic type in Great Britain. They were designed by
Henry Ivatt in 1897. In total 22 were built between 1898 and 1903 at Doncaster Works. The class were commonly known as 'Klondykes' , after the 1897 Klondike
gold rush. They could reach speeds of up to 90 mph.
</item 75>

<item 76>
USS Don (1862)
USS "Don" (1862) was a captured British steam-operated cargo ship acquired by the Union Navy from the prize court during the American Civil War.
</item 76>

<item 77>
Pre-dreadnought battleship
Pre-dreadnoughts carried guns of several different calibres, for different roles in ship-to-ship combat. The main armament was four heavy guns, mounted in two
centre-line turrets fore and aft. Very few pre-dreadnoughts deviated from this arrangement. These guns were slow-firing, and initially of limited accuracy; but
they were the only guns heavy enough to penetrate the thick armour which protected the engines, magazines, and main guns of enemy battleships.The most common
calibre for the main armament was 12-inch (305 mm), although some ships used smaller guns because they could attain higher rates of fire; British battleships
from the Majestic class onwards carried this calibre, as did French ships from the Charlemagne class (laid down in 1894). Japan, importing most of its guns from
Britain, used 12-inch guns.
</item 77>

<item 78>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 78>

<item 79>
Lieutenant Boomer
Lieutenant Boomer, later known as Colonel Boomer, was a character on the 1978-1979 television series "Battlestar Galactica" and its spin-off series "Galactica
1980". He was portrayed on both series by Herbert Jefferson Jr. Boomer was a lieutenant in the Colonial Service, an officer with a background in engineering and
communications. He was also an ace Colonial Viper pilot, and had pulled a tour of duty in the frozen environment of Ice Station Thule; this made Boomer useful
for similar missions in the series, such as in the episode "Gun on Ice Planet Zero".
</item 79>

<item 80>
T-28
The Soviets had 411 T-28 tanks when the Germans invaded the Soviet Union in June 1941. A large majority of these were lost during the first two months of the
invasion, many of them abandoned after mechanical breakdown. Some T-28s took part in the 1941 winter defence of Leningrad and Moscow, but after late 1941, they
were rare in Red Army service; a few were operated by enemy forces.
</item 80>

<item 81>
77th Infantry Division (United Kingdom)
The 77th Infantry Division of the British Army was formed during the Second World War, from the re-organisation of the Devon and Cornwall County Division.
During its existence the division changed roles several times. On 20 December 1942, it became the 77th Infantry (Reserve) Division, training recruits in
infantry and armoured warfare. New recruits to the army were assigned to the 77th to complete their training.
</item 81>

<item 82>
QF 3-pounder Hotchkiss
The QF 3-pounder Hotchkiss or in French use Canon Hotchkiss à tir rapide de 47 mm were a family of long-lived light naval guns introduced in 1886 to defend
against new, small and fast vessels such as torpedo boats and later submarines. There were many variants produced, often under license which ranged in length
from 32 to 50 calibers but 40 caliber was the most common version. They were widely used by the navies of a number of nations and often used by both sides in a
conflict. They were also used ashore as coastal defense guns and later as an anti-aircraft gun, whether on improvised or specialized HA/LA mounts.
</item 82>

<item 83>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 83>

<item 84>
Victor-class submarine
The Victor class, Soviet designations Project 671 "Yorsh, Project 671RT "Syomga and Project 671RTM/RTMK "Shchuka", (NATO reporting names Victor I, Victor II and
Victor III respectively), are series of nuclear-powered attack submarines built in the Soviet Union and operated by the Soviet Navy. Since 1960s, 48 units were
built in total of the last remaining units are currently in service with the Russian Navy. The Victor-class submarines featured a teardrop shape, which allowed
them to travel at high speed. These vessels were primarily designed to protect Soviet surface fleets and to attack American ballistic missile submarines.
Project 671 begun in 1959 and design task was assigned to SKB-143, one of the two predecessors (the other being OKB-16) of the famous Malachite Central Design
Bureau, which would eventually become one of the three Soviet/Russian submarine design centers, along with Rubin Design Bureau and Lazurit Central Design
Bureau.
</item 84>

<item 85>
Jack Thomas Counter
He was 19 years old, and a private in the 1st Battalion, The King's (Liverpool) Regiment, British Army during the First World War when the following deed took
place for which he was awarded the VC.
</item 85>

<item 86>
6th Guards Motor Rifle Division
In an exchange of numbers, the 6th Guards Lvov Motor Rifle Division (First Formation) in Germany in 1985 became the 90th Guards Tank Division, while the 90th
Guards Tank Division became the 6th Guards Motor Rifle Division. The division in Poland disbanded a tank regiment and formed a motor rifle regiment, while the
division in Germany formed a tank regiment.
</item 86>

<item 87>
Lake-class patrol vessel
The Lake-class patrol vessel was a class of patrol vessels built in 1974 for the Royal New Zealand Navy by the British boat builders Brooke Marine.
</item 87>

<item 88>
Anti-aircraft warfare
After the Dambusters raid in 1943 an entirely new system was developed that was required to knock down any low-flying aircraft with a single hit. The first
attempt to produce such a system used a 50 mm gun, but this proved inaccurate and a new 55 mm gun replaced it. The system used a centralised control system
including both search and targeting radar, which calculated the aim point for the guns after considering windage and ballistics, and then sent electrical
commands to the guns, which used hydraulics to point themselves at high speeds. Operators simply fed the guns and selected the targets. This system, modern even
by today's standards, was in late development when the war ended.
</item 88>

<item 89>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 89>

<item 90>
German submarine U-751
German submarine "U-751" was a Type VIIC U-boat built for Nazi Germany's "Kriegsmarine" for service during World War II. Built as yard number 134 of the
Kriegsmarinewerft shipyard in Wilhelmshaven, she was commissioned on 31 January 1941. She served with 7th U-boat Flotilla until 1 June as a training boat, and
as an operational boat until 17 July 1942, under the command of "Korvettenkapitän" Gerhard Bigalk. "U-751" served in seven patrols with the 7th U-boat Flotilla,
sinking the escort carrier . The U-boat was attacked with depth charges from aircraft on 17 July 1942 and sank with the loss of all 48 crew members.
</item 90>

<item 91>
USS Daly (DD-519)
USS "Daly" (DD-519), a "Fletcher"-class destroyer, was a ship of the United States Navy named for Marine Sergeant Major Daniel Daly, (1873–1937), one of the
very few people to be twice awarded the Medal of Honor.
</item 91>

<item 92>
Crosley-class high speed transport
"Crosley"-class high speed transports were high speed transport ships that served in the United States Navy during World War II. Some stayed in commission long
enough to serve in the Korean War and the Vietnam War. All of them were converted from s during construction except for , which was converted a year after her
construction. After World War II ended, several of the ships were sold to Mexico, South Korea, Taiwan, and Colombia.
</item 92>

<item 93>
John F. Thorson
The United States Army ship which served in the Pacific Ocean at the end of World War II was named in his honor.
</item 93>

<item 94>
Svea-class coastal defence ship
The "Svea" class was a class of coastal defence ships of the Swedish Navy. The class comprised "Svea", "Göta" and "Thule".
</item 94>

<item 95>
Finnish Navy
When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war,
battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet
battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice
became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen
the air-defences of the city. They remained there for the rest of the war.
</item 95>

<item 96>
Aircraft carrier
The British Royal Navy is constructing two new larger STOVL aircraft carriers, the Queen Elizabeth class, to replace the three Invincible-class carriers. The
ships will be named HMS Queen Elizabeth and HMS Prince of Wales. They will be able to operate up to 40 aircraft in peace time with a tailored group of up to 50,
and will have a displacement of 70,600 tonnes. The ships are due to become operational from 2020. Their primary aircraft complement will be made up of F-35B
Lightning IIs, and their ship's company will number around 680 with the total complement rising to about 1,600 when the air group is embarked. Defensive weapons
will include the Phalanx Close-In Weapons System for anti-aircraft and anti-missile defence; also 30 mm Automated Small Calibre Guns and miniguns for use
against fast attack craft. The two ships will be the largest warships ever built for the Royal Navy.
</item 96>

<item 97>
LSV Berlin
As the tide of the war turned against Germany and Allied forces invaded the country, most military football sides were disbanded. "LSV Berlin" was lost in
September 1944, before the start of the 1944–45 season, its place in the Oberliga being taken by "SG OrPo Berlin".
</item 97>

<item 98>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 98>

<item 99>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 99>

<item 100>
Russian submarine Tver (K-456)
The K-456 "Tver" is a Russian Oscar class SSGN of the Russian Navy. It was commissioned in 1991 as part of the Russian Northern Fleet and was transferred to the
Russian Pacific Fleet in September 1993. The submarine is currently based at the Rybachiy Nuclear Submarine Base, in Vilyuchinsk, near Petropavlovsk-Kamchatsky.
</item 100>
=== END ITEM id=00d6a45c698bd56e ===

=== ITEM id=be0fd8c09fc990ae ===
Gold sentences and facts:
Sentence 0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson. When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
  Fact 0.0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell.
  Fact 0.1: Ain't Living Long Like This was released in 1978 by Warner Bros. Records.
  Fact 0.2: Ain't Living Long Like This failed to enter the Top Country Albums chart.
  Fact 0.3: The songs 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' were released as singles.
  Fact 0.4: The singles 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' all failed to chart within the top 40.
  Fact 0.5: Ain't Living Long Like This is considered one of Crowell's best and most influential albums.
  Fact 0.6: Brett Hartenbach of Allmusic said the album "not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer".
  Fact 0.7: Most of the songs on Ain't Living Long Like This were later covered by other artists, including The Oak Ridge Boys and Alan Jackson.
  Fact 0.8: When the album was re-released in 2002, the font on the cover was enlarged to make it more legible.
Sentence 1: The Houston Kid is the 10th album by American country music singer Rodney Crowell. It was released through Sugar Hill in 2001. The album includes the single "I Walk the Line Revisited", recorded in collaboration with Johnny Cash, which peaked at number 61 on the Hot Country Songs charts in late 1998.
  Fact 1.0: The Houston Kid is the 10th album by American country music singer Rodney Crowell.
  Fact 1.1: The Houston Kid was released through Sugar Hill in 2001.
  Fact 1.2: The Houston Kid includes the single 'I Walk the Line Revisited'.
  Fact 1.3: 'I Walk the Line Revisited' was recorded in collaboration with Johnny Cash.
  Fact 1.4: 'I Walk the Line Revisited' peaked at number 61 on the Hot Country Songs charts in late 1998.
Sentence 2: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 2.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 2.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 2.2: Warner Bros. Records was founded 60 years ago.
  Fact 2.3: Warner Bros. Records was founded by James Conkling.
  Fact 2.4: Warner Bros. Records is self-distributed in the US.
  Fact 2.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 2.6: Rhino Entertainment Company handles the re-issues of Warner Bros. Records.
  Fact 2.7: The genre of Warner Bros. Records is listed as Various.
  Fact 2.8: Warner Bros. Records has country of origin United States.
  Fact 2.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 2.10: Warner Bros. Records has the official website warnerbrosrecords.com.

Retrieved items:
<item 1>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 1>

<item 2>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 2>

<item 3>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 3>

<item 4>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 4>

<item 5>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 5>

<item 6>
Breakwater Cat
Breakwater Cat is the tenth album by American singer Thelma Houston, released in 1980 on RCA Records. The 12" single "Suspicious Minds" became a popular club
hit. "Breakwater Cat" contains five songs written by Jimmy Webb, who was also the executive producer of the album.
</item 6>

<item 7>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 7>

<item 8>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 8>

<item 9>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 9>

<item 10>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 10>

<item 11>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 11>

<item 12>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 12>

<item 13>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 13>

<item 14>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 14>

<item 15>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 15>

<item 16>
The Houston Kid
The Houston Kid is the 10th album by American country music singer Rodney Crowell. It was released through Sugar Hill in 2001. The album includes the single "I
Walk the Line Revisited", recorded in collaboration with Johnny Cash, which peaked at number 61 on the Hot Country Songs charts in late 1998.
</item 16>

<item 17>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 17>

<item 18>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 18>

<item 19>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 19>

<item 20>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 20>
=== END ITEM id=be0fd8c09fc990ae ===
