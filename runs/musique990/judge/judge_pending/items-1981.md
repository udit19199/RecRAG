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

This file has 7 items.

=== ITEM id=65f3c858e24ef45c ===
Gold sentences and facts:
Sentence 0: USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
  Fact 0.0: USS 'Mahan' (DLG-11/DDG-42) was a guided missile destroyer in the United States Navy.
  Fact 0.1: USS 'Mahan' was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914).
  Fact 0.2: USS 'Mahan' was laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957.
  Fact 0.3: USS 'Mahan' was launched on 7 October 1959.
  Fact 0.4: USS 'Mahan' was sponsored by Mrs. H. P. Smith, wife of Vice Adm. Harold Page Smith.
  Fact 0.5: USS 'Mahan' was commissioned on 25 December 1960.
  Fact 0.6: USS 'Mahan' was reclassified as a guided missile destroyer on 30 June 1975.
  Fact 0.7: USS 'Mahan' was designated DDG-42 when reclassified.
  Fact 0.8: USS 'Mahan' was decommissioned on 15 June 1993.
  Fact 0.9: USS 'Mahan' was stricken from the Naval Vessel Register on 15 June 1993.
Sentence 1: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 1.0: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) was the 'frigate'.
  Fact 1.1: The first major post-war U.S. Navy warships were originally designated destroyer leaders.
  Fact 1.2: The first major post-war U.S. Navy warships were reclassified in 1975 as guided missile cruisers, except those that became guided missile destroyers.
  Fact 1.3: The first major post-war U.S. Navy warships grew out of the last all-gun destroyers of the 1950s.
  Fact 1.4: In the middle 1970s, a class of ships entered service, optimized for anti-submarine warfare.
  Fact 1.5: A special class of guided missile destroyers was produced for the Shah of Iran.
  Fact 1.6: Due to the Iranian Revolution, these ships could not be delivered to Iran.
  Fact 1.7: These ships were added to the U.S. Navy.
Sentence 2: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 2.0: The United States Navy's 'Sea, Air, and Land' Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force.
  Fact 2.1: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 2.2: Among the Navy SEALs' main functions is conducting small-unit maritime military operations.
  Fact 2.3: The small-unit maritime operations originate from, and return to, a river, ocean, swamp, delta, or coastline.
  Fact 2.4: The Navy SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.

Retrieved items:
<item 1>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 1>

<item 2>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 2>

<item 3>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 3>

<item 4>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 4>

<item 5>
USS Sanderling (AM-37)
USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 5>

<item 6>
USS Daly (DD-519)
USS "Daly" (DD-519), a "Fletcher"-class destroyer, was a ship of the United States Navy named for Marine Sergeant Major Daniel Daly, (1873–1937), one of the
very few people to be twice awarded the Medal of Honor.
</item 6>

<item 7>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 7>

<item 8>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 8>

<item 9>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 9>

<item 10>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 10>
=== END ITEM id=65f3c858e24ef45c ===

=== ITEM id=5d28522aa18356fc ===
Gold sentences and facts:
Sentence 0: Lee Aaron is the self-titled fourth studio album by singer Lee Aaron, released on 17 February 1987 through Attic Records; a remastered edition was reissued in 2002 through Unidisc Music. It is Aaron's third-highest charting album, reaching No. 39 on the Canadian albums chart and remaining on that chart for seventeen weeks, as well as reaching the top 60 in three other countries. Two singles reached the Canadian singles chart: "Only Human" at No. 44 and "Goin' Off the Deep End" at No. 93.
  Fact 0.0: Lee Aaron is the self-titled fourth studio album by singer Lee Aaron.
  Fact 0.1: Lee Aaron was released on 17 February 1987 through Attic Records.
  Fact 0.2: A remastered edition of Lee Aaron was reissued in 2002 through Unidisc Music.
  Fact 0.3: Lee Aaron is Aaron's third-highest charting album.
  Fact 0.4: Lee Aaron reached No. 39 on the Canadian albums chart.
  Fact 0.5: Lee Aaron remained on the Canadian albums chart for seventeen weeks.
  Fact 0.6: Lee Aaron reached the top 60 in three other countries.
  Fact 0.7: The single Only Human reached No. 44 on the Canadian singles chart.
  Fact 0.8: The single Goin' Off the Deep End reached No. 93 on the Canadian singles chart.
Sentence 1: Emotional Rain is the seventh studio album by singer Lee Aaron, released on August 3, 1994 through A&M Records (Canada) and in 1995 through Koch Entertainment (Europe); it was later reissued in 2004 through Solid Gold Records.
  Fact 1.0: Emotional Rain is the seventh studio album by singer Lee Aaron.
  Fact 1.1: Emotional Rain was released on August 3, 1994 through A&M Records (Canada).
  Fact 1.2: Emotional Rain was released in 1995 through Koch Entertainment (Europe).
  Fact 1.3: Emotional Rain was later reissued in 2004 through Solid Gold Records.

Retrieved items:
<item 1>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 1>

<item 2>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 2>

<item 3>
Fire and Rain (song)
``Fire and Rain ''is a folk rock song written and performed by James Taylor. Released on Warner Bros. Records as a single from his second album, Sweet Baby
James, in February 1970, the song follows Taylor's reaction to the suicide of Suzanne Schnerr, a childhood friend, and his experiences with drug addiction and
fame. After its release,`` Fire and Rain'' peaked at number two on RPM's Canada Top Singles chart and at number three on the Billboard Hot 100.
</item 3>

<item 4>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 4>

<item 5>
Rain, Hail or Shine
Rain, Hail or Shine, an album by The Battlefield Band, was released in 1998 on the Temple Records label. The total running time is 45:38.
</item 5>

<item 6>
Rain on the Window
Rain on the Window is an album by English saxophonist John Surman with organist Howard Moody recorded in 2006 and released on the ECM label.
</item 6>

<item 7>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 7>

<item 8>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 8>

<item 9>
Crying in the Rain
"Crying in the Rain" is a song written by Howard Greenfield and Carole King and originally recorded by The Everly Brothers. The single peaked at #6 on the U.S.
pop charts in 1962.
</item 9>

<item 10>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 10>

<item 11>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 11>

<item 12>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 12>

<item 13>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 13>

<item 14>
Emotional Rain
Emotional Rain is the seventh studio album by singer Lee Aaron, released on August 3, 1994 through A&M Records (Canada) and in 1995 through Koch Entertainment
(Europe); it was later reissued in 2004 through Solid Gold Records.
</item 14>

<item 15>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 15>

<item 16>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 16>

<item 17>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 17>

<item 18>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 18>

<item 19>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 19>

<item 20>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 20>
=== END ITEM id=5d28522aa18356fc ===

=== ITEM id=0a3ecd652f3fa16e ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel is officially the State of Israel.
  Fact 0.1: Israel is a sovereign state in Western Asia.
  Fact 0.2: The name Israel is pronounced /ˈɪzreɪəl/ or /ˈɪzriːəl/.
  Fact 0.3: The Hebrew name of Israel is Yisrā'el.
  Fact 0.4: The Arabic name of Israel is Isrāʼīl.
  Fact 0.5: Israel is situated in the Middle East.
  Fact 0.6: Israel is at the southeastern shore of the Mediterranean Sea.
  Fact 0.7: Israel is on the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.8: Israel shares land borders with Lebanon to the north.
  Fact 0.9: Israel shares a land border with Syria in the northeast.
  Fact 0.10: Israel shares a land border with Jordan on the east.
  Fact 0.11: Israel borders the Palestinian territories to the east and west.
  Fact 0.12: The Palestinian territories comprise the West Bank and the Gaza Strip.
  Fact 0.13: The West Bank lies to the east of Israel and the Gaza Strip lies to the west.
  Fact 0.14: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.15: The Palestinian territories are partially controlled by Israel.
  Fact 0.16: Israel shares a land border with Egypt to the southwest.
  Fact 0.17: Israel contains geographically diverse features within its relatively small area.
  Fact 0.18: Israel's financial and technology center is Tel Aviv.
  Fact 0.19: Jerusalem is the self-designated capital of Israel.
  Fact 0.20: Jerusalem is the most populous individual city under the country's governmental administration.
  Fact 0.21: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud, the Saudi royal family, emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Abdulaziz's wars of conquest resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 2.4: The Kingdom's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 2.9: The Saudi government estimates the country at 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of the country's size vary between 2,149,690 and 2,240,000 square kilometres.
  Fact 2.11: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Major-General Chaim Herzog (; 17 September 1918 – 17 April 1997) was an Israeli politician, general, lawyer and author who served as the sixth President of Israel between 1983 and 1993. Born in Belfast and raised predominantly in Dublin, the son of Ireland's Chief Rabbi Yitzhak HaLevi Herzog, he emigrated to Mandatory Palestine in 1935 and served in the Haganah Jewish paramilitary group during the 1936–39 Arab revolt. In the British Army during World War II, latterly as an officer, he received the nickname "Vivian" because the British could not pronounce "Chaim". He returned to Palestine after the war and, following the end of the British Mandate and Israel's Declaration of Independence in 1948, operated in the battles for Latrun during the 1948 Arab–Israeli War. He retired from the Israel Defence Forces in 1962 with the rank of Major-General.
  Fact 3.0: Major-General Chaim Herzog was born on 17 September 1918.
  Fact 3.1: Major-General Chaim Herzog died on 17 April 1997.
  Fact 3.2: Chaim Herzog was an Israeli politician, general, lawyer and author.
  Fact 3.3: Chaim Herzog served as the sixth President of Israel between 1983 and 1993.
  Fact 3.4: Chaim Herzog was born in Belfast.
  Fact 3.5: Chaim Herzog was raised predominantly in Dublin.
  Fact 3.6: Chaim Herzog was the son of Ireland's Chief Rabbi Yitzhak HaLevi Herzog.
  Fact 3.7: Chaim Herzog emigrated to Mandatory Palestine in 1935.
  Fact 3.8: Chaim Herzog served in the Haganah Jewish paramilitary group during the 1936–39 Arab revolt.
  Fact 3.9: Chaim Herzog served in the British Army during World War II, latterly as an officer.
  Fact 3.10: Chaim Herzog received the nickname 'Vivian' because the British could not pronounce 'Chaim'.
  Fact 3.11: Chaim Herzog returned to Palestine after the war.
  Fact 3.12: After the end of the British Mandate and Israel's Declaration of Independence in 1948, Chaim Herzog operated in the battles for Latrun during the 1948 Arab–Israeli War.
  Fact 3.13: Chaim Herzog retired from the Israel Defence Forces in 1962 with the rank of Major-General.

Retrieved items:
<item 1>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 1>

<item 2>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 2>

<item 3>
Al Lith
Al Lith () is a city in the Tihamah region on the coast of the Red Sea south west of the holy city of Mecca. It is the fifth largest city in population in
Makkah Province, and it is one of the large sea ports of the Kingdom of Saudi Arabia on the Red Sea, and Miqat Yalamlam is located north of it. The estimated
population of Al Lith is over 72,000 people.
</item 3>

<item 4>
Al Markada
Al Markada (), also spelled Al Marked or Al Markad, is a locality in Dubai, United Arab Emirates (UAE). Located in western Dubai in Bur Dubai, Al Markada is
bordered to the north by Zabeel and Business Bay, to the south by Nad Al Sheba and Al Quoz and to the east by Bu Kadra. It is bounded to the north by route E 44
(Al Khail Road) and to the south by route D 69 (Muscat Road).
</item 4>

<item 5>
Alghanim Industries
Alghanim Industries is one of the largest privately owned companies in the Persian Gulf region, predominantly in Kuwait. A multinational company in outlook with
operations in 40 countries, Alghanim Industries is a multibillion-dollar conglomerate with more than 30 businesses. They also fund projects and provide loans
for non-UAE/Middle East countries. Alghanim Industries claimed that it collected revenues of $2.5 billion in 2009, although has not disclosed its financial
standing since.
</item 5>

<item 6>
Zubarah
Zubarah (), also referred to as Al Zubarah or Az Zubarah, is a ruined and ancient fort located on the north western coast of the Qatar peninsula in the Al
Shamal municipality, about 105 km from the Qatari capital of Doha. It was founded by Shaikh Muhammed bin Khalifa, the founder father of Al Khalifa royal family
of Bahrain, the main and principal Utub tribe in the first half of the eighteenth century. It was designated a UNESCO World Heritage Site in 2013.
</item 6>

<item 7>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 7>

<item 8>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 8>

<item 9>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 9>

<item 10>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 10>
=== END ITEM id=0a3ecd652f3fa16e ===

=== ITEM id=566da25dfdd65a09 ===
Gold sentences and facts:
Sentence 0: ]A 2001 Nissan Altima, 1N4DL01D81C212547 is the VIN of a blue rental car belonging to Alamo Rent a Car, that was found in the Portland International Jetport parking lot, following the September 11, 2001 attacks. It was issued a Massachusetts license plate 3335 VI.
  Fact 0.0: A 2001 Nissan Altima with VIN 1N4DL01D81C212547 is a blue rental car belonging to Alamo Rent a Car.
  Fact 0.1: The blue Nissan Altima rental car was found in the Portland International Jetport parking lot, following the September 11, 2001 attacks.
  Fact 0.2: The blue Nissan Altima rental car was issued a Massachusetts license plate 3335 VI.
Sentence 1: The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the earlier 1932 Type 11, but had a larger engine.
  Fact 1.0: The 1933 Datsun Type 12 was a small car produced by the Nissan corporation.
  Fact 1.1: The name Datsun was used by DAT for its line of small cars.
  Fact 1.2: After the DAT corporation was absorbed into Nissan, the Datsun small cars continued to be produced.
  Fact 1.3: After the DAT corporation was absorbed into Nissan, the original model name of the small cars was maintained.
  Fact 1.4: The Datsun Type 12 was basically similar to the earlier 1932 Type 11.
  Fact 1.5: The Datsun Type 12 had a larger engine than the 1932 Type 11.

Retrieved items:
<item 1>
Datsun Sports
The Datsun Sports (called Datsun Fairlady in the Japanese and Australian markets), was a series of roadsters produced by Nissan in the 1960s. The series was a
predecessor to the Z-car in the Fairlady line, and offered a competitor to the European MG, Triumph, Fiat and Alfa Romeo sports cars. The line began with the
1959 S211 and continued through 1970 with the SP311 and SR311 lines.
</item 1>

<item 2>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 2>

<item 3>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 3>

<item 4>
Mohamed Atta's Nissan
]A 2001 Nissan Altima, 1N4DL01D81C212547 is the VIN of a blue rental car belonging to Alamo Rent a Car, that was found in the Portland International Jetport
parking lot, following the September 11, 2001 attacks. It was issued a Massachusetts license plate 3335 VI.
</item 4>

<item 5>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 5>

<item 6>
Datsun
Datsun (, ) is an automobile brand owned by Nissan. Datsun's original production run began in 1931. From 1958 to 1986, only vehicles exported by Nissan were
identified as Datsun. By 1986 Nissan had phased out the Datsun name, but re-launched it in June 2013 as the brand for low-cost vehicles manufactured for
emerging markets.
</item 6>

<item 7>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 7>

<item 8>
Graph query row:
entity: Nissan
relationship: CREATED
related: Datsun Type 12
</item 8>

<item 9>
Datsun Type 12
The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT
corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the
earlier 1932 Type 11, but had a larger engine.
</item 9>

<item 10>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 10>
=== END ITEM id=566da25dfdd65a09 ===

=== ITEM id=3e917cd53ad8cfa5 ===
Gold sentences and facts:
Sentence 0: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 0.0: The United States Navy's Sea, Air, and Land Teams are commonly abbreviated as the Navy SEALs.
  Fact 0.1: The Navy SEALs are the U.S. Navy's primary special operations force.
  Fact 0.2: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 0.3: Among the SEALs' main functions is conducting small-unit maritime military operations.
  Fact 0.4: These operations originate from, and return to, a river, ocean, swamp, delta, or coastline.
  Fact 0.5: The SEALs are trained to operate in all environments (Sea, Air, and Land).
  Fact 0.6: The SEALs are named for those environments.
Sentence 1: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 1.0: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were 'frigates'.
  Fact 1.1: The ships were originally designated destroyer leaders.
  Fact 1.2: The ships were reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers).
  Fact 1.3: These ships grew out of the last all-gun destroyers of the 1950s.
  Fact 1.4: In the middle 1970s, the s entered service, optimized for anti-submarine warfare.
  Fact 1.5: A special class of guided missile destroyers was produced for the Shah of Iran.
  Fact 1.6: Due to the Iranian Revolution, these ships could not be delivered.
  Fact 1.7: These ships were added to the U.S. Navy.
Sentence 2: USS "Venus" (AK-135) was a in the service of the United States Navy in World War II. Originally liberty ship SS "William Williams", named after William Williams, a signer of the Declaration of Independence, it was taken over by the Navy after being damaged in a torpedo attack and renamed after the planet Venus. It was the only ship of the Navy to bear this name.
  Fact 2.0: USS Venus (AK-135) was a ship in the service of the United States Navy in World War II.
  Fact 2.1: USS Venus was originally liberty ship SS William Williams.
  Fact 2.2: SS William Williams was named after William Williams, a signer of the Declaration of Independence.
  Fact 2.3: The ship was taken over by the Navy after being damaged in a torpedo attack.
  Fact 2.4: The ship was renamed after the planet Venus.
  Fact 2.5: USS Venus was the only ship of the Navy to bear this name.

Retrieved items:
<item 1>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 1>

<item 2>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 2>

<item 3>
USS Venus (AK-135)
USS "Venus" (AK-135) was a in the service of the United States Navy in World War II. Originally liberty ship SS "William Williams", named after William
Williams, a signer of the Declaration of Independence, it was taken over by the Navy after being damaged in a torpedo attack and renamed after the planet Venus.
It was the only ship of the Navy to bear this name.
</item 3>

<item 4>
List of destroyer classes of the Royal Navy
This is a list of destroyer classes of the Royal Navy of the United Kingdom, organised chronologically by entry into service.
</item 4>

<item 5>
Seal Online
After two years, a website was created for Seal Online. It had a post announcing the arrival of Seal Online in English to the United States. The English Seal
Online was finally released on 19 November 2007 at 8pm EST by YNK Interactive.
</item 5>

<item 6>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 6>

<item 7>
HMS Bristol (D23)
HMS "Bristol" (D23) is a Type 82 destroyer, the only vessel of her class to be built for the Royal Navy. Originally intended as the first of a class of large
destroyers to escort the CVA-01 aircraft carriers projected to come into service in the early 1970s, "Bristol" turned out to be a unique ship: the rest of the
class were cancelled with the CVA-01 carriers in the 1966 Strategic Defence Review. Following a long career which included the Falklands War, she was converted
into a training ship in 1987 and continues to serve in that role. HMS "Bristol" is named after the English city of Bristol.
</item 7>

<item 8>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 8>

<item 9>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 9>

<item 10>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 10>
=== END ITEM id=3e917cd53ad8cfa5 ===

=== ITEM id=b6644c34cd20d68c ===
Gold sentences and facts:
Sentence 0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo), Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
  Fact 0.0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6).
  Fact 0.1: Antonio Vivaldi composed two concertos for two mandolins and orchestra.
  Fact 0.2: Wolfgang Amadeus Mozart placed the mandolin in his 1787 work Don Giovanni.
  Fact 0.3: Beethoven created four variations of the mandolin.
  Fact 0.4: Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707.
  Fact 0.5: George Frideric Handel composed Alexander Balus in 1748.
  Fact 0.6: Giovani Battista Gervasio composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.7: Giuseppe Giuliano composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.8: Emanuele Barbella composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.9: Domenico Scarlatti composed Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo.
  Fact 0.10: Addiego Guerra composed a Sonata in G major for Mandolin and Basso Continuo.
Sentence 1: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and is now a significant tourist attraction in the city.
  Fact 1.0: The Rialto Bridge is the oldest of the four bridges spanning the Grand Canal in Venice, Italy.
  Fact 1.1: The Rialto Bridge is called Ponte di Rialto in Italian and Ponte de Rialto in Venetian.
  Fact 1.2: The Rialto Bridge connects the sestieri (districts) of San Marco and San Polo.
  Fact 1.3: The Rialto Bridge has been rebuilt several times since its first construction as a pontoon bridge in the 12th century.
  Fact 1.4: The Rialto Bridge is now a significant tourist attraction in the city of Venice.
Sentence 2: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 2.0: Orlando furioso RV 819 is a three-act opera.
  Fact 2.1: Orlando furioso RV 819 was staged at the Teatro San Angelo, Venice, in 1714.
  Fact 2.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 2.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 2.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 2.5: Giovanni Alberto Ristori's 'Orlando furioso' was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 2.6: The music of Giovanni Alberto Ristori's 'Orlando furioso' survives in a few fragments retained in the score of RV 819.
  Fact 2.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera a RV number.
  Fact 2.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 2.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.

Retrieved items:
<item 1>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 1>

<item 2>
Frédéric Chopin
The two mature piano sonatas (No. 2, Op. 35, written in 1839 and No. 3, Op. 58, written in 1844) are in four movements. In Op. 35, Chopin was able to combine
within a formal large musical structure many elements of his virtuosic piano technique—"a kind of dialogue between the public pianism of the brilliant style and
the German sonata principle". The last movement, a brief (75-bar) perpetuum mobile in which the hands play in unmodified octave unison throughout, was found
shocking and unmusical by contemporaries, including Schumann. The Op. 58 sonata is closer to the German tradition, including many passages of complex
counterpoint, "worthy of Brahms" according to the music historians Kornel Michałowski and Jim Samson.
</item 2>

<item 3>
Overture in the French style, BWV 831
The Overture in the French style, BWV 831, original title Ouvertüre nach Französischer Art, also known as the French Overture and published as the second half
of Clavier-Übung II in 1735 (paired with the "Italian Concerto"), is a suite in B minor for two-manual harpsichord written by Johann Sebastian Bach. An earlier
version of this work exists, in the key of C minor (BWV 831a); the work was transposed into B minor to complete the cycle of tonalities in Parts One and Two of
the Clavier-Übung. The keys of the six Partitas (B major, C minor, A minor, D major, G major, E minor) form a sequence of intervals going up and then down by
increasing amounts: a second up (B to C), a third down (C to A), a fourth up (A to D), a fifth down (D to G), and finally a sixth up (G to E).
</item 3>

<item 4>
Chromatic Fantasia and Fugue
The Chromatic Fantasia and Fugue in D minor, , is a work for harpsichord by Johann Sebastian Bach. Bach probably composed it during his time in Köthen from 1717
to 1723. The piece was already regarded as a unique masterpiece during his lifetime. It is now often played on piano.
</item 4>

<item 5>
Clarinet Concerto No. 2 (Weber)
Carl Maria von Weber wrote his Clarinet Concerto No. 2 in E major, Op. 74, J. 118 in 1811, and premiered on December 25, 1813. It is composed of three
movements:
</item 5>

<item 6>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 6>

<item 7>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 7>

<item 8>
Violin Concerto (Mendelssohn)
Felix Mendelssohn's Violin Concerto in E minor, Op. 64, is his last large orchestral work. It forms an important part of the violin repertoire and is one of the
most popular and most frequently performed violin concertos in history. A typical performance lasts just under half an hour.
</item 8>

<item 9>
Cello Concerto No. 2 (Haydn)
Joseph Haydn's Concerto No. 2 in D Major for cello and orchestra, Hob. VIIb/2, Op. 101, was composed in 1783 for Antonín Kraft, a cellist of Prince Nikolaus's
Esterházy Orchestra.
</item 9>

<item 10>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 10>
=== END ITEM id=b6644c34cd20d68c ===

=== ITEM id=6a5da9a8a0dfc559 ===
Gold sentences and facts:
Sentence 0: The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated as church in most English translations of the New Testament.
  Fact 0.0: The Apostolic sees claim to have been founded by one or more of the apostles of Jesus.
  Fact 0.1: The apostles are said to have dispersed from Jerusalem sometime after the crucifixion of Jesus, c. 26 -- 36.
  Fact 0.2: The dispersal of the apostles perhaps followed the Great Commission.
  Fact 0.3: Early Christians gathered in small private homes, known as house churches.
  Fact 0.4: A city's whole Christian community would also be called a church.
  Fact 0.5: The Greek noun ἐκκλησία literally means assembly, gathering, or congregation.
  Fact 0.6: The Greek noun ἐκκλησία is translated as church in most English translations of the New Testament.
Sentence 1: Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism. Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey. Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the Kaaba.
  Fact 1.0: Al-Aqsa Mosque is also known as Al-Aqsa and Bayt al-Maqdis.
  Fact 1.1: The Arabic name of Al-Aqsa Mosque, المسجد الاقصى, means 'the Farthest Mosque'.
  Fact 1.2: Al-Aqsa Mosque is the third holiest site in Islam.
  Fact 1.3: Al-Aqsa Mosque is located in the Old City of Jerusalem.
  Fact 1.4: The entire site on which the silver-domed mosque sits, along with the Dome of the Rock, seventeen gates, and four minarets, was historically known as the Al-Aqsa Mosque.
  Fact 1.5: Today a narrower definition of Al-Aqsa Mosque prevails.
  Fact 1.6: The wider compound is usually referred to as al-Haram ash-Sharif (the Noble Sanctuary), or the Temple Mount.
  Fact 1.7: The Temple Mount is the holiest site in Judaism.
  Fact 1.8: Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al-Aqsa during the Night Journey.
  Fact 1.9: Islamic tradition holds that Muhammad led prayers towards al-Aqsa until the seventeenth month after the emigration.
  Fact 1.10: Islamic tradition holds that God then directed Muhammad to turn towards the Kaaba.
Sentence 2: Vasilopita (, "Vasilópita", lit. '(St.) Basil-pie' or 'king pie', see below) is a New Year's Day bread or cake in Greece and many other areas in eastern Europe and the Balkans which contains a hidden coin or trinket which gives good luck to the receiver, like the Western European king cake. It is associated with Saint Basil's day, January 1, in most of Greece, but in some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas. It is made of a variety of dough, depending on regional and family tradition, including tsoureki. In some families, instead of dough, it is made from a custard base called galatopita (literally milk-pita). The pie is also known as Chronópita (Χρονόπιτα  χρόνος: "chrónos ⇨ time/year" + πίτα: "píta ⇨ pie"), meaning New Year's Pie.
  Fact 2.0: Vasilopita is a New Year's Day bread or cake in Greece and many other areas in eastern Europe and the Balkans.
  Fact 2.1: Vasilopita contains a hidden coin or trinket which gives good luck to the receiver.
  Fact 2.2: Vasilopita is like the Western European king cake.
  Fact 2.3: Vasilopita literally means '(St.) Basil-pie' or 'king pie'.
  Fact 2.4: Vasilopita is associated with Saint Basil's day, January 1, in most of Greece.
  Fact 2.5: In some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas.
  Fact 2.6: Vasilopita is made of a variety of dough, depending on regional and family tradition, including tsoureki.
  Fact 2.7: In some families, Vasilopita is made from a custard base called galatopita instead of dough.
  Fact 2.8: Galatopita literally means milk-pita.
  Fact 2.9: Vasilopita is also known as Chronópita.
  Fact 2.10: Chronópita combines 'chrónos' (time/year) and 'píta' (pie).
  Fact 2.11: Chronópita means New Year's Pie.

Retrieved items:
<item 1>
Sultan Ahmed Mosque
The Sultan Ahmed Mosque or Sultan Ahmet Mosque (Turkish: Sultan Ahmet Camii) is a historic mosque located in Istanbul, Turkey. A popular tourist site, the
Sultan Ahmed Mosque continues to function as a mosque today; men still kneel in prayer on the mosque's lush red carpet after the call to prayer. The Blue
Mosque, as it is popularly known, was constructed between 1609 and 1616 during the rule of Ahmed I. Its Külliye contains Ahmed's tomb, a madrasah and a hospice.
Hand - painted blue tiles adorn the mosque's interior walls, and at night the mosque is bathed in blue as lights frame the mosque's five main domes, six
minarets and eight secondary domes. It sits next to the Hagia Sophia, another popular tourist site.
</item 1>

<item 2>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 2>

<item 3>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 3>

<item 4>
St. Peter's Basilica
The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti
Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
</item 4>

<item 5>
Đakovo Cathedral
Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism. The St. Peter Cathedral in Đakovo is the town's most famous landmark and
the most important sacral object.
</item 5>

<item 6>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 6>

<item 7>
Đakovo Cathedral
The Đakovo Cathedral or Cathedral basilica of St. Peter () is the cathedral of the Roman Catholic Archdiocese of Đakovo-Osijek in Đakovo, Croatia.
</item 7>

<item 8>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 8>

<item 9>
Gethsemane
Gethsemane (Greek: Γεθσημανή, Gethsemane; Hebrew: גת שמנים ‎, Gat Shmanim; Classical Syriac: ܓܕܣܡܢ ‎, Gaḏ Šmānê, lit. ``oil press '') is an urban garden at the
foot of the Mount of Olives in Jerusalem, most famous as the place where Jesus prayed and his disciples slept the night before his crucifixion; i.e. the site
recorded as where the agony in the garden took place.
</item 9>

<item 10>
Esztergom Basilica
The Primatial Basilica of the Blessed Virgin Mary Assumed Into Heaven and St Adalbert (), also known as the Esztergom Basilica (), is an ecclesiastic basilica
in Esztergom, Hungary, the mother church of the Archdiocese of Esztergom-Budapest, and the seat of the Catholic Church in Hungary. It is dedicated to the Saint
Mary of the Assumption and Saint Adalbert.
</item 10>

<item 11>
Southern Europe
The predominant religion is southern Europe is Christianity. Christianity spread throughout Southern Europe during the Roman Empire, and Christianity was
adopted as the official religion of the Roman Empire in the year 380 AD. Due to the historical break of the Christian Church into the western half based in Rome
and the eastern half based in Constantinople, different branches of Christianity are prodominent in different parts of Europe. Christians in the western half of
Southern Europe — e.g., Portugal, Spain, Italy — are generally Roman Catholic. Christians in the eastern half of Southern Europe — e.g., Greece, Macedonia — are
generally Greek Orthodox.
</item 11>

<item 12>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 12>

<item 13>
Innsbruck Cathedral
Innsbruck Cathedral, also known as the Cathedral of St. James (), is an eighteenth-century Baroque cathedral of the Roman Catholic Diocese of Innsbruck in the
city of Innsbruck, Austria, dedicated to the apostle Saint James, son of Zebedee. Based on designs by the architect Johann Jakob Herkomer, the cathedral was
built between 1717 and 1724 on the site of a twelfth-century Romanesque church. The interior is enclosed by three domed vaults spanning the nave, and a dome
with lantern above the chancel. With its lavish Baroque interior, executed in part by the Asam brothers, St. James is considered among the most important
Baroque buildings in the Tyrol.
</item 13>

<item 14>
Al-Aqsa Mosque
Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the
Kaaba.
</item 14>

<item 15>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 15>

<item 16>
Mosaic
Later fresco replaced the more labor-intensive technique of mosaic in Western-Europe, although mosaics were sometimes used as decoration on medieval cathedrals.
The Royal Basilica of the Hungarian kings in Székesfehérvár (Alba Regia) had a mosaic decoration in the apse. It was probably a work of Venetian or Ravennese
craftsmen, executed in the first decades of the 11th century. The mosaic was almost totally destroyed together with the basilica in the 17th century. The Golden
Gate of the St. Vitus Cathedral in Prague got its name from the golden 14th-century mosaic of the Last Judgement above the portal. It was executed by Venetian
craftsmen.
</item 16>

<item 17>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 17>

<item 18>
Casa Verona's Mosque
Casa Verona's Mosque is a mosque in the Muthialpet area of Georgetown in Chennai, India. It is one of the oldest mosques in the city and was constructed by Casa
Verona, a "dubash" of the British East India Company.
</item 18>

<item 19>
Pantheon, Rome
The Pantheon (/ ˈpænθiən / or US: / ˈpænθiɒn /; Latin: Pantheum, from Greek Πάνθειον Pantheion, ``(temple) of all the gods '') is a former Roman temple, now a
church, in Rome, Italy, on the site of an earlier temple commissioned by Marcus Agrippa during the reign of Augustus (27 BC -- 14 AD). The present building was
completed by the emperor Hadrian and probably dedicated about 126 AD. He retained Agrippa's original inscription, which has caused confusion over its date of
construction as the original Pantheon burned down, so it is not certain when the present one was built.
</item 19>

<item 20>
Monastery of the Virgins
The Monastery of the Virgins is a structure uncovered during Benjamin Mazar's excavations south of Jerusalem's Temple Mount. The large number of Christian
religious finds from the site have prompted its identification with a monastery described by a pilgrim, Theodosius the archdeacon, in his "De Situ Terrae
Sanctae", a work of the early 6th century. The building was constructed in the 4th century on the remains of an earlier Herodian building identified with the
Second Temple courthouse, and was destroyed during the Persian sack of Jerusalem in 614.
</item 20>

<item 21>
Gregorian calendar
Easter was the Sunday after the 15th day of this moon, whose 14th day was allowed to precede the equinox. Where the two systems produced different dates there
was generally a compromise so that both churches were able to celebrate on the same day. By the 10th century all churches (except some on the eastern border of
the Byzantine Empire) had adopted the Alexandrian Easter, which still placed the vernal equinox on 21 March, although Bede had already noted its drift in 725—it
had drifted even further by the 16th century.
</item 21>

<item 22>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 22>

<item 23>
Dome of the Rock
It was initially completed in 691 CE at the order of Umayyad Caliph Abd al - Malik during the Second Fitna, built on the site of the Roman temple of Jupiter
Capitolinus, which had in turn been built on the site of the Second Jewish Temple, destroyed during the Roman Siege of Jerusalem in 70 CE. The original dome
collapsed in 1015 and was rebuilt in 1022 -- 23. The Dome of the Rock is in its core one of the oldest extant works of Islamic architecture.
</item 23>

<item 24>
Vasilopita
Vasilopita (, "Vasilópita", lit. '(St.) Basil-pie' or 'king pie', see below) is a New Year's Day bread or cake in Greece and many other areas in eastern Europe
and the Balkans which contains a hidden coin or trinket which gives good luck to the receiver, like the Western European king cake. It is associated with Saint
Basil's day, January 1, in most of Greece, but in some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas.
It is made of a variety of dough, depending on regional and family tradition, including tsoureki. In some families, instead of dough, it is made from a custard
base called galatopita (literally milk-pita). The pie is also known as Chronópita (Χρονόπιτα  χρόνος: "chrónos ⇨ time/year" + πίτα: "píta ⇨ pie"), meaning New
Year's Pie.
</item 24>

<item 25>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 25>

<item 26>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 26>

<item 27>
Ieud Hill Church
The Ieud Hill Church (), dedicated to the Nativity of the Virgin, is a Romanian Orthodox church in Ieud Commune, Maramureș County, Romania. Built in the early
17th century, it is one of eight buildings that make up the wooden churches of Maramureș UNESCO World Heritage Site, and is also listed as a historic monument
by the country's Ministry of Culture and Religious Affairs. Its name comes from the fact that it is located on a hill, and is used to distinguish it from the
Ieud Valley Church.
</item 27>

<item 28>
Armenians
The first Armenian churches were built between the 4th and 7th century, beginning when Armenia converted to Christianity, and ending with the Arab invasion of
Armenia. The early churches were mostly simple basilicas, but some with side apses. By the fifth century the typical cupola cone in the center had become widely
used. By the seventh century, centrally planned churches had been built and a more complicated niched buttress and radiating Hrip'simé style had formed. By the
time of the Arab invasion, most of what we now know as classical Armenian architecture had formed.
</item 28>

<item 29>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 29>

<item 30>
Old St. Peter's Basilica
St. Peter's Basilica Basilica Sancti Petri 19th - century drawing of St. Peter's Basilica as it is thought to have looked around 1450. The Vatican Obelisk is on
the left, still standing on the spot where it was erected on the orders of the Emperor Caligula in 37 A.D. Basic information Geographic coordinates 41 ° 54 ′ 8
''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ / 41.90222; 12.45333 Coordinates: 41 ° 54 ′ 8 ''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ /
41.90222; 12.45333 Affiliation Roman Catholic Country Papal States Year consecrated c. 360 Ecclesiastical or organizational status Major basilica Architectural
description Architectural style Ancient Roman architecture Groundbreaking 326 - 333 (326 - 333) Completed c. 360 (c. 360)
</item 30>

<item 31>
Valens Aqueduct
The Valens Aqueduct ( or "Bozdoğan Kemeri", meaning "Aqueduct of the Grey Falcon"; , "Agōgós tou hýdatos", meaning simply "aqueduct") is a Roman aqueduct which
was the major water-providing system of the Eastern Roman capital of Constantinople (modern Istanbul, Turkey). Completed by Roman Emperor Valens in the late 4th
century AD, it was maintained and used by the Byzantines and later the Ottomans, and remains one of the most important landmarks of the city.
</item 31>

<item 32>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 32>

<item 33>
Mosque of al-Zahir Baybars
The Mosque of al-Zahir Baybars is a mosque built in Cairo, Egypt by the Mamluk Sultan al-Zahir Baybars al-Bunduqdari (r. 1260-1277).
</item 33>

<item 34>
Kashi Vishwanath Temple
The temple has been referred to in Hindu scriptures for a very long time as a central part of worship in the Shaiva philosophy. It has been destroyed and
re-constructed a number of times in history. The last structure was demolished by Aurangzeb, the sixth Mughal emperor who constructed the Gyanvapi Mosque on its
site. The current structure was built on an adjacent site by the Maratha ruler, Ahilya Bai Holkar of Indore in 1780.
</item 34>

<item 35>
Eutaw Place Temple
Eutaw Place Temple is a large, eclectically-styled former synagogue on Eutaw Place in the Bolton Hill neighborhood of Baltimore, Maryland. The temple was
constructed to serve the German Jewish immigrant community. Originally built as a synagogue for the Temple Oheb Shalom congregation, the property was sold to
the Prince Hall Masons in 1960. It was built in 1892 as the second home of the Oheb Shalom congregation, and borrows design elements from the Great Synagogue of
Florence. The architect was Joseph Evans Sperry of Baltimore.
</item 35>

<item 36>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 36>

<item 37>
Rosetta Stone
The stone, carved in black granodiorite during the Hellenistic period, is believed to have originally been displayed within a temple, possibly at nearby Sais.
It was probably moved during the early Christian or medieval period, and was eventually used as building material in the construction of Fort Julien near the
town of Rashid (Rosetta) in the Nile Delta. It was rediscovered there in July 1799 by a French soldier named Pierre - François Bouchard during the Napoleonic
campaign in Egypt. It was the first Ancient Egyptian bilingual text recovered in modern times, and it aroused widespread public interest with its potential to
decipher this previously untranslated hieroglyphic language. Lithographic copies and plaster casts began circulating among European museums and scholars.
Meanwhile, British troops defeated the French in Egypt in 1801, and the original stone came into British possession under the Capitulation of Alexandria and was
transported to London. It has been on public display at the British Museum almost continuously since 1802, and is the most - visited object there.
</item 37>

<item 38>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 38>

<item 39>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 39>

<item 40>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 40>

<item 41>
San Pietro, Modena
The Monastery and Church of San Pietro (St Peter) is a building complex located on Via San Pietro in central Modena, Italy. The site still hosts an active
Benedictine monastery, and the temple now serves as a parish church.
</item 41>

<item 42>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 42>

<item 43>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 43>

<item 44>
Early centers of Christianity
The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the
crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a
city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated
as church in most English translations of the New Testament.
</item 44>

<item 45>
Mosaic
Some of the best examples of later Islamic mosaics were produced in Moorish Spain. The golden mosaics in the mihrab and the central dome of the Great Mosque in
Corduba have a decidedly Byzantine character. They were made between 965 and 970 by local craftsmen, supervised by a master mosaicist from Constantinople, who
was sent by the Byzantine Emperor to the Umayyad Caliph of Spain. The decoration is composed of colorful floral arabesques and wide bands of Arab calligraphy.
The mosaics were purported to evoke the glamour of the Great Mosque in Damascus, which was lost for the Umayyad family.
</item 45>

<item 46>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 46>

<item 47>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 47>

<item 48>
Al-Aqsa Mosque
Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa
and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque
sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition
prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism.
Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey.
</item 48>

<item 49>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 49>

<item 50>
State church of the Roman Empire
Nicene Christianity became the state church of the Roman Empire with the Edict of Thessalonica in 380 AD, when Emperor Theodosius I made it the Empire's sole
authorized religion. The Eastern Orthodox Church, Oriental Orthodoxy, and the Catholic Church each claim to be the historical continuation of this church in its
original form, but do not identify with it in the caesaropapist form that it took later. Unlike Constantine I, who with the Edict of Milan of 313 AD had
established tolerance for Christianity without placing it above other religions and whose involvement in matters of the Christian faith extended to convoking
councils of bishops who were to determine doctrine and to presiding at their meetings, but not to determining doctrine himself, Theodosius established a single
Christian doctrine (specified as that professed by Pope Damasus I of Rome and Pope Peter II of Alexandria) as the Empire's official religion.
</item 50>
=== END ITEM id=6a5da9a8a0dfc559 ===
