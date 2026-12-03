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

This file has 1 items.

=== ITEM id=02bfd175aa9834ea ===
Gold sentences and facts:
Sentence 0: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 0.0: The Navy SEALs, also called Sea, Air, and Land Teams, are the U.S. Navy's primary special operations force.
  Fact 0.1: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 0.2: The Navy SEALs are commonly abbreviated from Sea, Air, and Land Teams.
Sentence 1: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 1.0: A main function of the Navy SEALs is conducting small-unit maritime military operations.
  Fact 1.1: These operations originate from and return to a river, ocean, swamp, delta, or coastline.
Sentence 2: USS "Tarawa" (CV/CVA/CVS-40, AVT-12) was one of 24 s built during and shortly after World War II for the United States Navy. The ship was the first US Navy ship to bear the name, and was named for the bloody 1943 Battle of Tarawa. "Tarawa" was commissioned in December 1945, too late to serve in World War II. After serving a short time in the Far East, she was decommissioned in 1949. She was soon recommissioned after the Korean War began, serving in the Atlantic as a replacement for carriers sent to Korea. In the early 1950s, she was redesignated an attack carrier (CVA) and then an antisubmarine warfare carrier (CVS). Except for one tour in the Far East, she spent her entire second career operating in the Atlantic and Caribbean. Consequently, "Tarawa" was the only ship of her class to never see combat action.
  Fact 2.0: The Navy SEALs are trained to operate in all environments.
  Fact 2.1: The environments are sea, air, and land, for which the Navy SEALs are named.

Retrieved items:
<item 1>
USS Kane (DD-235)
USS "Kane" (DD-235/APD-18) was a "Clemson"-class destroyer in the United States Navy during World War II. She was the first ship named for Elisha Kent Kane.
</item 1>

<item 2>
HMS Buzzard (1887)
HMS "Buzzard" was a "Nymphe"-class composite screw sloop and the fourth ship of the Royal Navy to bear the name.
</item 2>

<item 3>
Battle of the Atlantic
Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73
were scuttled by their crews before the end of the war for various causes.
</item 3>

<item 4>
German submarine U-751
German submarine "U-751" was a Type VIIC U-boat built for Nazi Germany's "Kriegsmarine" for service during World War II. Built as yard number 134 of the
Kriegsmarinewerft shipyard in Wilhelmshaven, she was commissioned on 31 January 1941. She served with 7th U-boat Flotilla until 1 June as a training boat, and
as an operational boat until 17 July 1942, under the command of "Korvettenkapitän" Gerhard Bigalk. "U-751" served in seven patrols with the 7th U-boat Flotilla,
sinking the escort carrier . The U-boat was attacked with depth charges from aircraft on 17 July 1942 and sank with the loss of all 48 crew members.
</item 4>

<item 5>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 5>

<item 6>
List of destroyer classes of the Royal Navy
This is a list of destroyer classes of the Royal Navy of the United Kingdom, organised chronologically by entry into service.
</item 6>

<item 7>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 7>

<item 8>
USS Macdonough (DD-351)
The third USS "Macdonough" (DD-351) was a "Farragut"-class destroyer in the United States Navy during World War II. She was named for Thomas Macdonough.
</item 8>

<item 9>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 9>

<item 10>
John F. Thorson
The United States Army ship which served in the Pacific Ocean at the end of World War II was named in his honor.
</item 10>

<item 11>
Canadian Armed Forces
The Armed Forces' 115,349 personnel are divided into a hierarchy of numerous ranks of officers and non-commissioned members. The governor general appoints, on
the advice of the prime minister, the Chief of the Defence Staff (CDS) as the highest ranking commissioned officer in the Armed Forces and who, as head of the
Armed Forces Council, is in command of the Canadian Forces. The Armed Forces Council generally operates from National Defence Headquarters (NDHQ) in Ottawa,
Ontario. On the Armed Forces Council sit the heads of Canadian Joint Operations Command and Canadian Special Operations Forces Command, the Vice Chief of the
Defence Staff, and the heads of the Royal Canadian Navy, the Canadian Army, the Royal Canadian Air Force and other key Level 1 organizations. The sovereign and
most other members of the Canadian Royal Family also act as colonels-in-chief, honorary air commodores, air commodores-in-chief, admirals, and captains-general
of Canadian Forces units, though these positions are ceremonial.
</item 11>

<item 12>
Canadian Armed Forces
This unified institution consists of sea, land, and air elements referred to as the Royal Canadian Navy (RCN), Canadian Army, and Royal Canadian Air Force
(RCAF). Personnel may belong to either the Regular Force or the Reserve Force, which has four sub-components: the Primary Reserve, Supplementary Reserve, Cadet
Organizations Administration and Training Service, and the Canadian Rangers. Under the National Defence Act, the Canadian Armed Forces are an entity separate
and distinct from the Department of National Defence (the federal government department responsible for administration and formation of defence policy), which
also exists as the civilian support system for the Forces.
</item 12>

<item 13>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 13>

<item 14>
United States Air Force
Command and control is "the exercise of authority and direction by a properly designated commander over assigned and attached forces in the accomplishment of
the mission. Command and control functions are performed through an arrangement of personnel, equipment, communications, facilities, and procedures employed by
a commander in planning, directing, coordinating, and controlling forces and operations in the accomplishment of the mission" (JP 1-02). This core function
includes all of the C2-related capabilities and activities associated with air, space, cyberspace, nuclear, and agile combat support operations to achieve
strategic, operational, and tactical objectives.
</item 14>

<item 15>
USS Clara Dolsen (1862)
USS "Clara Dolsen" (1862) was a large steamer captured by the Union Navy during the American Civil War. She served the Union Navy in river operations and as an
"receiving ship" auxiliary.
</item 15>

<item 16>
R-class patrol boat
The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of
the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare
vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the
vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five
vessels.
</item 16>

<item 17>
USS Jarvis (DD-799)
Clearing Norfolk 5 January 1955, Jarvis sailed to the West Coast, arriving Long Beach 26 January. After training off the California Coast, she departed 21 April
on the first of five post-Korean War deployments to the Far East. As a unit of the powerful and versatile 7th Fleet, she ranged the Western Pacific from Japan
to the Philippines, ever alert to insure peace in the unsettled Far East. While on her 1955 deployment to the Far East, she supported the evacuation of
thousands of refugees from North to South Vietnam during Operation Passage to Freedom. During all her deployments she conducted patrols in the Formosa Strait to
help stabilize the Nationalist-Communist struggle and prevent the invasion of Formosa from the mainland. In 1958 she provided valuable assistance for the
Chinese Nationalists during the threatened Communist invasion of Quemoy and Matsu.
</item 17>

<item 18>
Warrior-class ironclad
The "Warrior"-class ironclads were a class of two warships built for the Royal Navy between 1859 and 1862, the first ocean-going ironclads with iron hulls ever
constructed. The ships were designed as armoured frigates in response to an invasion scare sparked by the launch of the and her three sisters in 1858. They were
initially armed with a mix of rifled breech-loading and muzzle-loading smoothbore guns, but the Armstrong breech-loading guns proved unreliable and were
ultimately withdrawn from service.
</item 18>

<item 19>
USS Sanderling (AM-37)
USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 19>

<item 20>
Mississippi-class battleship
The first several years of the 20th century were a period of confusion and transition in US naval strategy, tactics, and ship design. The "Mississippi" class,
along with the preceding , were designed based on lessons learned in the Spanish–American War, but while they were under construction, the Russo-Japanese War,
war games, and experimentation demonstrated new priorities and concepts which would influence future designs. This was also a period where rapid development of
techniques and training in the use of large guns made the inclusion of rapid-fire intermediate and secondary weapons unnecessary. Future US designs would reduce
the confusing array of guns sizes in predreadnought battleships and rely on one gun size for the main armament, the "all-big-gun" concept, along with many small
guns of a uniform caliber to combat small vessels in close proximity.
</item 20>

<item 21>
Tuvalu
A Naval Construction Battalion (Seabees) built a sea plane ramp on the lagoon side of Fongafale islet for seaplane operations by both short and long range
seaplanes and a compacted coral runway was also constructed on Fongafale, with runways also constructed to create Nanumea Airfield and Nukufetau Airfield. USN
Patrol Torpedo Boats (PTs) were based at Funafuti from 2 November 1942 to 11 May 1944.
</item 21>

<item 22>
Victor-class submarine
The Victor class, Soviet designations Project 671 "Yorsh, Project 671RT "Syomga and Project 671RTM/RTMK "Shchuka", (NATO reporting names Victor I, Victor II and
Victor III respectively), are series of nuclear-powered attack submarines built in the Soviet Union and operated by the Soviet Navy. Since 1960s, 48 units were
built in total of the last remaining units are currently in service with the Russian Navy. The Victor-class submarines featured a teardrop shape, which allowed
them to travel at high speed. These vessels were primarily designed to protect Soviet surface fleets and to attack American ballistic missile submarines.
Project 671 begun in 1959 and design task was assigned to SKB-143, one of the two predecessors (the other being OKB-16) of the famous Malachite Central Design
Bureau, which would eventually become one of the three Soviet/Russian submarine design centers, along with Rubin Design Bureau and Lazurit Central Design
Bureau.
</item 22>

<item 23>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 23>

<item 24>
Western Air Defense Sector
The WADS is one of two Sectors responsible to the North American Aerospace Defense Command (NORAD) and the Continental NORAD Region for peacetime air
sovereignty, strategic air defense, and airborne counter-drug operations in the continental United States. The other sector is the Eastern Air Defense Sector
(EADS). There was a third Sector, the Southeast Air Defense Sector, located at Tyndall Air Force Base in Florida; but it was closed in 2006.
</item 24>

<item 25>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 25>

<item 26>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 26>

<item 27>
Aircraft carrier
Modern navies that operate such aircraft carriers treat them as the capital ship of the fleet, a role previously held by the battleship. This change took place
during World War II in response to air power becoming a significant factor in warfare, driven by the superior range, flexibility and effectiveness of
carrier-launched aircraft. Following the war, carrier operations continued to increase in size and importance. Supercarriers, displacing 75,000 tonnes or
greater, have become the pinnacle of carrier development. Some are powered by nuclear reactors and form the core of a fleet designed to operate far from home.
Amphibious assault ships, such as USS Tarawa and HMS Ocean, serve the purpose of carrying and landing Marines, and operate a large contingent of helicopters for
that purpose. Also known as "commando carriers" or "helicopter carriers", many have the capability to operate VSTOL aircraft.
</item 27>

<item 28>
USS Watts (DD-567)
USS "Watts" (DD-567) was a "Fletcher"-class destroyer of the United States Navy. It was named for Captain John Watts ("ca."1778–1823), who fought French
privateers during the Quasi-War with France.
</item 28>

<item 29>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 29>

<item 30>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 30>

<item 31>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 31>

<item 32>
USS Don (1862)
USS "Don" (1862) was a captured British steam-operated cargo ship acquired by the Union Navy from the prize court during the American Civil War.
</item 32>

<item 33>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 33>

<item 34>
Denel 35mm Dual Purpose Gun
The Denel 35mm Dual Purpose Gun (35DPG) is a close-in weapon system (CIWS) for warships built in South Africa by Denel Land Systems. It is currently in service
on the Valour class frigates of the South African Navy.
</item 34>

<item 35>
SM UB-27
SM "UB-27" was a German Type UB II submarine or U-boat in the German Imperial Navy () during World War I. The U-boat was ordered on 30 April 1915 and launched
on 10 February 1916. She was commissioned into the German Imperial Navy on 23 February 1916 as SM "UB-27". "UB-27" sank 11 ships in 17 patrols for a total of .
</item 35>

<item 36>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 36>

<item 37>
Aircraft carrier
The British Royal Navy is constructing two new larger STOVL aircraft carriers, the Queen Elizabeth class, to replace the three Invincible-class carriers. The
ships will be named HMS Queen Elizabeth and HMS Prince of Wales. They will be able to operate up to 40 aircraft in peace time with a tailored group of up to 50,
and will have a displacement of 70,600 tonnes. The ships are due to become operational from 2020. Their primary aircraft complement will be made up of F-35B
Lightning IIs, and their ship's company will number around 680 with the total complement rising to about 1,600 when the air group is embarked. Defensive weapons
will include the Phalanx Close-In Weapons System for anti-aircraft and anti-missile defence; also 30 mm Automated Small Calibre Guns and miniguns for use
against fast attack craft. The two ships will be the largest warships ever built for the Royal Navy.
</item 37>

<item 38>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 38>

<item 39>
VX-6
Air Development Squadron Six (VX-6 or AIRDEVRON SIX, commonly referred to by its nickname, "puckered penguins") was a United States Navy Air Development
Squadron based at McMurdo Station, Antarctica. Established at Naval Air Station Patuxent River, Maryland on 17 January 1955, the squadron's mission was to
conduct operations in support of Operation Deep Freeze, the operational component of the United States Antarctic Program.
</item 39>

<item 40>
USS Reliable (SP-352)
USS "Reliable" (SP-352) was a boat or ship which the United States Navy at least considered for service during World War I. Although she received the section
patrol number 352, no record of her characteristics or service have been found.
</item 40>

<item 41>
USS Venus (AK-135)
USS "Venus" (AK-135) was a in the service of the United States Navy in World War II. Originally liberty ship SS "William Williams", named after William
Williams, a signer of the Declaration of Independence, it was taken over by the Navy after being damaged in a torpedo attack and renamed after the planet Venus.
It was the only ship of the Navy to bear this name.
</item 41>

<item 42>
Crosley-class high speed transport
"Crosley"-class high speed transports were high speed transport ships that served in the United States Navy during World War II. Some stayed in commission long
enough to serve in the Korean War and the Vietnam War. All of them were converted from s during construction except for , which was converted a year after her
construction. After World War II ended, several of the ships were sold to Mexico, South Korea, Taiwan, and Colombia.
</item 42>

<item 43>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 43>

<item 44>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 44>

<item 45>
Russian submarine Tver (K-456)
The K-456 "Tver" is a Russian Oscar class SSGN of the Russian Navy. It was commissioned in 1991 as part of the Russian Northern Fleet and was transferred to the
Russian Pacific Fleet in September 1993. The submarine is currently based at the Rybachiy Nuclear Submarine Base, in Vilyuchinsk, near Petropavlovsk-Kamchatsky.
</item 45>

<item 46>
Walrus-class submarine
The "Walrus"-class submarine is the only submarine class currently in operation in the Royal Netherlands Navy. The boats have been in service since 1990 and are
all named after sea mammals.
</item 46>

<item 47>
USS Goff (DD-247)
USS "Goff" (DD-247) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Secretary of the Navy Nathan Goff, Jr.
</item 47>

<item 48>
United States Fish and Wildlife Service
The USFWS originated in 1871 as the United States Commission on Fish and Fisheries, more commonly referred to as the United States Fish Commission, created by
the United States Congress with the purpose of studying and recommending solutions to a noted decline in the stocks of food fish. Spencer Fullerton Baird was
appointed its first commissioner. In 1903, the Fish Commission was reorganized as the United States Bureau of Fisheries.
</item 48>

<item 49>
Nigerian Navy
Nigerian Navy Active 1956 -- present Country Nigeria Type Navy Part of Ministry of Defence Nigerian Armed Forces Motto (s) ``Onward Together ''Fleet 2
amphibious tank landing ships 3 frigates 2 offshore patrol vessels 2 minesweepers 9 fast patrol boats 4 patrol cutters 4 corvettes 16 inshore patrol crafts
Engagements Nigerian Civil War First Liberian Civil War Sierra Leone Civil War Conflict in the Niger Delta Boko Haram insurgency Northern Mali War Invasion of
the Gambia Website http://www.navy.mil.ng/ Commanders Commander - in - Chief President Muhammadu Buhari Chief of Naval Staff Vice Admiral Ibok - Ete Ekwe Ibas
Insignia Naval Ensign Naval Ensign (1960 - 1998) Aircraft flown Attack Lynx Reconnaissance Aerostar Trainer AgustaWestland AW109
</item 49>

<item 50>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 50>

<item 51>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 51>

<item 52>
Seal Online
After two years, a website was created for Seal Online. It had a post announcing the arrival of Seal Online in English to the United States. The English Seal
Online was finally released on 19 November 2007 at 8pm EST by YNK Interactive.
</item 52>

<item 53>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 53>

<item 54>
USS Tarawa (CV-40)
USS "Tarawa" (CV/CVA/CVS-40, AVT-12) was one of 24 s built during and shortly after World War II for the United States Navy. The ship was the first US Navy ship
to bear the name, and was named for the bloody 1943 Battle of Tarawa. "Tarawa" was commissioned in December 1945, too late to serve in World War II. After
serving a short time in the Far East, she was decommissioned in 1949. She was soon recommissioned after the Korean War began, serving in the Atlantic as a
replacement for carriers sent to Korea. In the early 1950s, she was redesignated an attack carrier (CVA) and then an antisubmarine warfare carrier (CVS). Except
for one tour in the Far East, she spent her entire second career operating in the Atlantic and Caribbean. Consequently, "Tarawa" was the only ship of her class
to never see combat action.
</item 54>

<item 55>
PT boat
A PT boat (short for Patrol Torpedo boat) was a torpedo - armed fast attack craft used by the United States Navy in World War II. It was small, fast, and
inexpensive to build, valued for its maneuverability and speed but hampered at the beginning of the war by ineffective torpedoes, limited armament, and
comparatively fragile construction that limited some of the variants to coastal waters.
</item 55>

<item 56>
HMS Bristol (D23)
HMS "Bristol" (D23) is a Type 82 destroyer, the only vessel of her class to be built for the Royal Navy. Originally intended as the first of a class of large
destroyers to escort the CVA-01 aircraft carriers projected to come into service in the early 1970s, "Bristol" turned out to be a unique ship: the rest of the
class were cancelled with the CVA-01 carriers in the 1966 Strategic Defence Review. Following a long career which included the Falklands War, she was converted
into a training ship in 1987 and continues to serve in that role. HMS "Bristol" is named after the English city of Bristol.
</item 56>

<item 57>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 57>

<item 58>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 58>

<item 59>
Tuvalu
During the Pacific War Funafuti was used as a base to prepare for the subsequent seaborn attacks on the Gilbert Islands (Kiribati) that were occupied by
Japanese forces. The United States Marine Corps landed on Funafuti on 2 October 1942 and on Nanumea and Nukufetau in August 1943. The Japanese had already
occupied Tarawa and other islands in what is now Kiribati, but were delayed by the losses at the Battle of the Coral Sea. The islanders assisted the American
forces to build airfields on Funafuti, Nanumea and Nukufetau and to unload supplies from ships. On Funafuti the islanders shifted to the smaller islets so as to
allow the American forces to build the airfield and to build naval bases and port facilities on Fongafale.
</item 59>

<item 60>
Bustamante-class destroyer
The "Bustamante" class was a class of three destroyers of the Spanish Navy. They were built in Spain to a British design completing between 1914 and 1916. They
served until 1930–1932. The "Bustamante" class saw little service, spent mostly in a training squadron and patrolling the coasts of Spain. Compared to
contemporary foreign designs, the "Bustamante" class was considered outclassed, with poor armament and a lack of speed.
</item 60>

<item 61>
Robert Walmsley
Robert Walmsley was born in Aberdeen, Scotland, on 1 February 1941 and was educated at Fettes College in Edinburgh. He joined the Royal Navy as a Dartmouth
Cadet in 1958, and went on to read Mechanical Sciences at Queens' College, Cambridge, before taking up a range of seagoing appointments, mainly in submarines,
developing an expertise in nuclear propulsion. During his naval career he was at times Chairman of the Naval Nuclear Technical Safety Panel and Director
General, Submarines. For three years, he was the Assistant Chief of the Defence Staff for Communications, Command, Control and Information Systems. His final
naval appointment (in 1994) was as Controller of the Navy and member of the Navy Board as a vice admiral. He was appointed a Knight Commander of the Order of
the Bath in 1995.
</item 61>

<item 62>
Taisto-class motor torpedo boat
In 1943, the Finnish Navy was in great need for new motor torpedo boats and the Finnish ship designer Jarl Linblom studied the Finnish Navy's Italian-designed
motor torpedo boats and improved the design. The improved hull design gave them better seaworthiness and the boats could reach up to without armament. Six were
manufactured at "Turun Veneveistämö" during the war, and called the "Taisto class".
</item 62>

<item 63>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 63>

<item 64>
United States Army
The army is led by a civilian Secretary of the Army, who has the statutory authority to conduct all the affairs of the army under the authority, direction and
control of the Secretary of Defense. The Chief of Staff of the Army, who is the highest-ranked military officer in the army, serves as the principal military
adviser and executive agent for the Secretary of the Army, i.e., its service chief; and as a member of the Joint Chiefs of Staff, a body composed of the service
chiefs from each of the four military services belonging to the Department of Defense who advise the President of the United States, the Secretary of Defense,
and the National Security Council on operational military matters, under the guidance of the Chairman and Vice Chairman of the Joint Chiefs of Staff. In 1986,
the Goldwater–Nichols Act mandated that operational control of the services follows a chain of command from the President to the Secretary of Defense directly
to the unified combatant commanders, who have control of all armed forces units in their geographic or function area of responsibility. Thus, the secretaries of
the military departments (and their respective service chiefs underneath them) only have the responsibility to organize, train and equip their service
components.
</item 64>

<item 65>
Treaty
In the United States, the term "treaty" has a different, more restricted legal sense than exists in international law. United States law distinguishes what it
calls treaties from executive agreement, congressional-executive agreements, and sole executive agreements. All four classes are equally treaties under
international law; they are distinct only from the perspective of internal American law. The distinctions are primarily concerning their method of approval.
Whereas treaties require advice and consent by two-thirds of the Senators present, sole executive agreements may be executed by the President acting alone. Some
treaties grant the President the authority to fill in the gaps with executive agreements, rather than additional treaties or protocols. And finally,
congressional-executive agreements require majority approval by both the House and the Senate, either before or after the treaty is signed by the President.
</item 65>

<item 66>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 66>

<item 67>
HMS Laforey (G99)
HMS "Laforey" was a L-class destroyer of the Royal Navy. She was commissioned in and served during the Second World War, and was torpedoed and sunk by a U-boat
in 1944. She had been adopted by the civil community of Northampton in November 1941.
</item 67>

<item 68>
Pre-dreadnought battleship
Pre-dreadnoughts carried guns of several different calibres, for different roles in ship-to-ship combat. The main armament was four heavy guns, mounted in two
centre-line turrets fore and aft. Very few pre-dreadnoughts deviated from this arrangement. These guns were slow-firing, and initially of limited accuracy; but
they were the only guns heavy enough to penetrate the thick armour which protected the engines, magazines, and main guns of enemy battleships.The most common
calibre for the main armament was 12-inch (305 mm), although some ships used smaller guns because they could attain higher rates of fire; British battleships
from the Majestic class onwards carried this calibre, as did French ships from the Charlemagne class (laid down in 1894). Japan, importing most of its guns from
Britain, used 12-inch guns.
</item 68>

<item 69>
USS Catbird (AM-68)
USS "Catbird" (AM-68) was the lead ship of her class of two naval trawlers, which were operated as minesweepers by the United States Navy during World War II.
</item 69>

<item 70>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 70>

<item 71>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 71>

<item 72>
Annual training
Annual training refers to the yearly training period conducted by all National Guard and Reserve components of the United States military pursuant to law and
military service directives.
</item 72>

<item 73>
USS Severn (1867)
The first USS "Severn" was a wooden screw sloop of war in commission in the United States Navy from 1869 to 1871. She was named for Severn River in Maryland.
</item 73>

<item 74>
Finnish coastal defence ship Ilmarinen
Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan
shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the
Navy from 1 May 1933 until her demise on 13 September 1941.
</item 74>

<item 75>
List of destroyer classes of the United States Navy
The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer
leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the
1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah
of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
</item 75>

<item 76>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 76>

<item 77>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War. ''However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 77>

<item 78>
USS Dextrous (AM-341)
USS "Dextrous" (AM-341) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 78>

<item 79>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 79>

<item 80>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 80>

<item 81>
USS Daly (DD-519)
USS "Daly" (DD-519), a "Fletcher"-class destroyer, was a ship of the United States Navy named for Marine Sergeant Major Daniel Daly, (1873–1937), one of the
very few people to be twice awarded the Medal of Honor.
</item 81>

<item 82>
Seal River (Manitoba)
The Seal River is a river in the Northern Region of Manitoba, Canada. It travels from Shethanei Lake to the Hudson Bay. The river was nominated for the Canadian
Heritage Rivers System in 1987 and was officially listed in 1992.
</item 82>

<item 83>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War ''. However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 83>

<item 84>
United States v. Seale
United States v. Seale is a federal criminal case in the United States, in which Ku Klux Klan member James Ford Seale was prosecuted and convicted for his role
in the racially motivated murders in 1964 of two black teens.
</item 84>

<item 85>
Svea-class coastal defence ship
The "Svea" class was a class of coastal defence ships of the Swedish Navy. The class comprised "Svea", "Göta" and "Thule".
</item 85>

<item 86>
Lake-class patrol vessel
The Lake-class patrol vessel was a class of patrol vessels built in 1974 for the Royal New Zealand Navy by the British boat builders Brooke Marine.
</item 86>

<item 87>
USS Kilty (DD-137)
USS "Kilty" (DD–137) was a "Wickes"-class destroyer in the United States Navy. She was the first ship named for Admiral Augustus Kilty.
</item 87>

<item 88>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 88>

<item 89>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 89>

<item 90>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 90>

<item 91>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 91>

<item 92>
Warsaw
The mermaid (syrenka) is Warsaw's symbol and can be found on statues throughout the city and on the city's coat of arms. This imagery has been in use since at
least the mid-14th century. The oldest existing armed seal of Warsaw is from the year 1390, consisting of a round seal bordered with the Latin inscription
Sigilium Civitatis Varsoviensis (Seal of the city of Warsaw). City records as far back as 1609 document the use of a crude form of a sea monster with a female
upper body and holding a sword in its claws. In 1653 the poet Zygmunt Laukowski asks the question:
</item 92>

<item 93>
Elephant seal
Elephant seals spend up to 80% of their lives in the ocean. They can hold their breath for more than 100 minutes -- longer than any other noncetacean mammal.
Elephant seals dive to 1,550 m beneath the ocean's surface (the deepest recorded dive of an elephant seal is 2,388 m (7,835 ft) by a southern elephant seal).
The average depth of their dives is about 300 to 600 m (980 to 1,970 ft), typically for around 20 minutes for females and 60 minutes for males, as they search
for their favorite foods, which are skates, rays, squid, octopuses, eels, small sharks and large fish. Their stomachs also often contain gastroliths. They spend
only brief amounts of time at the surface to rest in between dives (2 - 3 minutes). Females tend to dive a bit deeper due to their prey source.
</item 93>

<item 94>
Kearsarge-class battleship
The "Kearsarge"-class battleships were two pre-dreadnought battleships built for the United States Navy at the beginning of the 20th century. They were designed
to be used for coastal defense. Both of the ships, and , were authorized in 1895 and commissioned in 1900. Neither ship participated in a major battle, although
they participated in the Great White Fleet, the oldest ships on the cruise. "Kentucky" was decommissioned in 1920 and sold for scrap in 1923. "Kearsarge" was
also decommissioned in 1920, although it was then converted into a crane ship, and served in that capacity until scrapping in 1955.
</item 94>

<item 95>
United States Army
The army provides trained forces to the combatant commanders for use as directed by the Secretary of Defense.
</item 95>

<item 96>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 96>

<item 97>
USS Brownson (DD-868)
USS "Brownson" (DD-868), a "Gearing"-class destroyer, was the second ship of the United States Navy to be named for Rear Admiral Willard H. Brownson, USN
(1845–1935).
</item 97>

<item 98>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 98>

<item 99>
Separation of powers under the United States Constitution
The president is the civilian Commander in Chief of the Army and Navy of the United States. He has the authority to command them to take appropriate military
action in the event of a sudden crisis. However, only the Congress is explicitly granted the power to declare war per se, as well as to raise, fund and maintain
the armed forces. Congress also has the duty and authority to prescribe the laws and regulations under which the armed forces operate, such as the Uniform Code
of Military Justice, and requires that all Generals and Admirals appointed by the president be confirmed by a majority vote of the Senate before they can assume
their office.
</item 99>

<item 100>
HMAS Doomba
HMAS "Doomba was a Royal Australian Navy (RAN) warship of World War II. Built for the Royal Navy around the end of World War I as the Hunt-class minesweeper HMS
"Wexford, the ship only saw two years of service before she was decommissioned in 1921 and sold to the Doomba Shipping Company. The vessel was renamed SS
"Doomba", converted into a passenger ship, and operated in the waters around Brisbane until 1939, when she was requisitioned by the RAN for wartime service.
Serving first as an auxiliary minehunter, then an auxiliary anti-submarine vessel, HMAS "Doomba" was purchased outright by the RAN in 1940, and served until
early 1946, when she was sold and converted into a linseed oil lighter. "Doomba" was scuttled off Dee Why, New South Wales in 1976.
</item 100>
=== END ITEM id=02bfd175aa9834ea ===
