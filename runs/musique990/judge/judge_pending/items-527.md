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

This file has 6 items.

=== ITEM id=cca091094ecf6337 ===
Gold sentences and facts:
Sentence 0: He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life, marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
  Fact 0.0: He made significant career progress through the court of King Vajiravudh.
  Fact 0.1: He left government office to work privately.
  Fact 0.2: The country went through political change that abolished absolute monarchy.
  Fact 0.3: The political change decreased government employment of foreigners.
  Fact 0.4: By adopting a Thai identity and way of life, he remained a relevant and respected figure in Thai architecture.
  Fact 0.5: By marrying a Thai woman and settling down permanently, he remained a relevant and respected figure in Thai architecture.
  Fact 0.6: He later became a lecturer at Chulalongkorn University.
  Fact 0.7: His works include various royal residences and public institutions.
  Fact 0.8: His works ranged in style from Venetian Gothic to modernist.
  Fact 0.9: His works incorporated Thai traditional styles as well.
  Fact 0.10: He contributed to much of Bangkok's architectural heritage.
  Fact 0.11: No complete records of his works were kept.
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 1.1: The neighbours of Bang Bon, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 1.2: The neighbours of Bang Bon include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province.
  Fact 1.3: The neighbours of Bang Bon include Nong Khaem District of Bangkok.
Sentence 2: The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island Koh Phi Phi.
  Fact 2.0: The Beach is a 2000 English-language drama film.
  Fact 2.1: The Beach was directed by Danny Boyle.
  Fact 2.2: The Beach is based on the 1996 novel of the same name by Alex Garland.
  Fact 2.3: John Hodge adapted the novel for the film The Beach.
  Fact 2.4: The Beach stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle.
  Fact 2.5: The Beach was filmed on the Thai island Koh Phi Phi.

Retrieved items:
<item 1>
Marina Giordana
Marina began her acting career with a role in the Italian comedy "Che notte quella notte!" (1976) and the little-known film "Quella strana voglia d'amare"
(1977) but her best-known film is the gritty crime thriller "La belva col mitra" (a.k.a. "The Beast With a Gun") from 1977, starring Helmut Berger and Marisa
Mell.
</item 1>

<item 2>
Muscle Beach Party
Muscle Beach Party (1964) is the second of seven beach party films produced by American International Pictures. It stars Frankie Avalon and Annette Funicello
and was directed by William Asher, who also directed four other films in this series.
</item 2>

<item 3>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 3>

<item 4>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 4>

<item 5>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 5>

<item 6>
Saving Private Ryan
An elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his knees overcome with
emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion. They suffer heavy
losses in assaulting German defensive positions of artillery and machine guns raining down intense fire on the American forces. Captain John H. Miller of the
2nd Ranger Battalion assembles a group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier lies face
- down in the bloody surf; his pack is stenciled Ryan, S.
</item 6>

<item 7>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 7>

<item 8>
Saving Private Ryan
In the present day, an elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his
knees overcome with emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion.
They suffer heavy losses in assaulting German positions defended by artillery and machine guns. Captain John H. Miller of the 2nd Ranger Battalion assembles a
group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier is face down in the bloody surf; his pack
is stenciled Ryan, S.
</item 8>

<item 9>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 9>

<item 10>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 10>

<item 11>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 11>

<item 12>
L'allenatore nel pallone 2
L'allenatore nel pallone 2 (also known as "Trainer on the Beach 2") is an Italian comedy film of 2008 directed by Sergio Martino. The film is a sequel of
"L'allenatore nel pallone".
</item 12>

<item 13>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 13>

<item 14>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 14>

<item 15>
The Beaches of Agnès
The Beaches of Agnès () is a 2008 French documentary film directed by Agnès Varda. The film is an autobiographical essay where Varda revisits places from her
past, reminisces about life and celebrates her 80th birthday on camera. Varda said it would most likely be her last film, but released the documentary Faces
Places a decade later.
</item 15>

<item 16>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 16>

<item 17>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 17>

<item 18>
Lorenzo Baraldi
Lorenzo Baraldi studied at the faculty of set design of the "Istituto d'Arte Paolo Toschi" in Parma, Italy, and attended the set decoration classes of the
Accademia di Belle Arti di Brera in Milan. He taught set decoration at the Accademia di Belle Arti in Viterbo from 1993 to 1995, at the "Centro Sperimentale di
Cinematografia" from 1994 to 1995, at the "Accademia di Costume e Moda" in Rome from 1995 to 1998, at the "Associazione Scenografi Costumisti e Arredatori" from
1998 to 1999, at the "Istituto Europeo di Design" (I.E.D.) during the academic year 2005–2006, and in the Campus for arts student of the "Sannio Film Festival"
in the years 2008 and 2009. He made a series of lectures on scenography and scenotechnics at the "Istituto d'Arte Paolo Toschi" in Parma in winter 1996 and in
2000–2001.
</item 18>

<item 19>
Planet of the Apes (1968 film)
Filming began on May 21, 1967, and ended on August 10, 1967. Most of the early scenes of a desert - like terrain were shot in northern Arizona near the Grand
Canyon, the Colorado River, Lake Powell, Glen Canyon and other locations near Page, Arizona Most scenes of the ape village, interiors and exteriors, were filmed
on the Fox Ranch in Malibu Creek State Park, northwest of Los Angeles, essentially the backlot of 20th Century Fox. The concluding beach scenes were filmed on a
stretch of California seacoast between Malibu and Oxnard with cliffs that towered 130 feet above the shore. Reaching the beach on foot was virtually impossible,
so cast, crew, film equipment, and even horses had to be lowered in by helicopter. The home movies of Roddy McDowall (on YouTube) show makeup, the Ape Village
set and the beach site / set - a wooden ramp was built around the point from Westward Beach to Pirates Cove for access to the beach set.
</item 19>

<item 20>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 20>
=== END ITEM id=cca091094ecf6337 ===

=== ITEM id=a50d6376cc3ca19f ===
Gold sentences and facts:
Sentence 0: Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64 systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
  Fact 0.0: Microsoft Hyper-V is codenamed Viridian.
  Fact 0.1: Microsoft Hyper-V was formerly known as Windows Server Virtualization.
  Fact 0.2: Microsoft Hyper-V is a native hypervisor.
  Fact 0.3: Microsoft Hyper-V can create virtual machines on x86-64 systems running Windows.
  Fact 0.4: Starting with Windows 8, Hyper-V superseded Windows Virtual PC.
  Fact 0.5: Hyper-V is the hardware virtualization component of the client editions of Windows NT.
  Fact 0.6: A server computer running Hyper-V can be configured to expose individual virtual machines to one or more networks.
Sentence 1: MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond, Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July 2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
  Fact 1.0: MSNBC is an American news cable and satellite television network.
  Fact 1.1: MSNBC provides news coverage and political commentary from NBC News on current events.
  Fact 1.2: MSNBC is owned by the NBCUniversal News Group.
  Fact 1.3: The NBCUniversal News Group is a unit of the NBCUniversal Television Group division of NBCUniversal.
  Fact 1.4: NBCUniversal is ultimately owned by Comcast.
  Fact 1.5: MSNBC and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit.
  Fact 1.6: The network's name comes from that 1996 partnership.
  Fact 1.7: msnbc.com and MSNBC had the same name.
  Fact 1.8: msnbc.com and MSNBC maintained separate corporate structures.
  Fact 1.9: msnbc.com and MSNBC maintained separate news operations.
  Fact 1.10: msnbc.com was headquartered on the Microsoft campus in Redmond, Washington.
  Fact 1.11: MSNBC operated out of NBC's headquarters in New York City.
  Fact 1.12: Microsoft divested its stakes in the MSNBC channel in 2005.
  Fact 1.13: Microsoft divested its stakes in msnbc.com in July 2012.
  Fact 1.14: The general news site was rebranded as NBCNews.com.
  Fact 1.15: A new msnbc.com was created as the online home of the cable channel.
Sentence 2: The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It is based on her former radio show of the same name. The show debuted on September 8, 2008.
  Fact 2.0: The Rachel Maddow Show is also abbreviated TRMS.
  Fact 2.1: The Rachel Maddow Show is a daily news and opinion television program.
  Fact 2.2: The Rachel Maddow Show airs on MSNBC.
  Fact 2.3: The Rachel Maddow Show runs in the 9:00 pm ET timeslot Monday through Friday.
  Fact 2.4: The Rachel Maddow Show is hosted by Rachel Maddow.
  Fact 2.5: Rachel Maddow gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC.
  Fact 2.6: The Rachel Maddow Show is based on Rachel Maddow's former radio show of the same name.
  Fact 2.7: The Rachel Maddow Show debuted on September 8, 2008.

Retrieved items:
<item 1>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 1>

<item 2>
MS-DOS
MS - DOS (/ ˌɛmˌɛsˈdɒs / em - ess - DOSS; acronym for Microsoft Disk Operating System) is an operating system for x86 - based personal computers mostly
developed by Microsoft. Collectively, MS - DOS, its rebranding as IBM PC DOS, and some operating systems attempting to be compatible with MS - DOS, are
sometimes referred to as ``DOS ''(which is also the generic acronym for disk operating system). MS - DOS was the main operating system for IBM PC compatible
personal computers during the 1980s and the early 1990s, when it was gradually superseded by operating systems offering a graphical user interface (GUI), in
various generations of the graphical Microsoft Windows operating system.
</item 2>

<item 3>
Windows Server 2012
Unlike its predecessor, Windows Server 2012 has no support for Itanium - based computers, and has four editions. Various features were added or improved over
Windows Server 2008 R2 (with many placing an emphasis on cloud computing), such as an updated version of Hyper - V, an IP address management role, a new version
of Windows Task Manager, and ReFS, a new file system. Windows Server 2012 received generally good reviews in spite of having included the same controversial
Metro - based user interface seen in Windows 8.
</item 3>

<item 4>
Hyper-V
Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64
systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of
Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
</item 4>

<item 5>
Windows Server 2012
Specification Windows Server 2012 Windows Server 2008 R2 Physical processors 64 64 Logical processors when Hyper - V is disabled 640 256 Logical processors when
Hyper - V is enabled 320 64 Memory 4 TB 2 TB Failover cluster nodes (in any single cluster) 64 16
</item 5>

<item 6>
Xbox One system software
The Xbox One system software, sometimes called the Xbox OS, is the operating system for the eighth-generation home video game console, Xbox One. It is a
Microsoft Windows-based operating system using the Hyper-V virtual machine monitor and contains separate operating systems for games and applications that can
run on the console. It is located on the internal HDD for day-to-day usage, while also being duplicated on the internal NAND storage of the console for recovery
purposes and factory reset functionality.
</item 6>

<item 7>
Windows Server 2016
Windows Server 2016 is a server operating system developed by Microsoft as part of the Windows NT family of operating systems, developed concurrently with
Windows 10. The first early preview version (Technical Preview) became available on 1 October 2014 together with the first technical preview of System Center.
Windows Server 2016 was released on 26 September 2016 at Microsoft's Ignite conference and became generally available on 12 October 2016.
</item 7>

<item 8>
Microsoft Windows version history
Microsoft Windows was announced by Bill Gates on November 10, 1983. Microsoft introduced Windows as a graphical user interface for MS - DOS, which had been
introduced a couple of years earlier. In the 1990s, the product line evolved from an operating environment into a fully complete, modern operating system over
two lines of development, each with their own separate codebase.
</item 8>

<item 9>
Windows NT
Windows NT is a family of operating systems produced by Microsoft, the first version of which was released on July 27, 1993. It is a processor-independent,
multiprocessing and multi-user operating system.
</item 9>

<item 10>
The Rachel Maddow Show
The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday
through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It
is based on her former radio show of the same name. The show debuted on September 8, 2008.
</item 10>
=== END ITEM id=a50d6376cc3ca19f ===

=== ITEM id=bddbf5bb0c59d025 ===
Gold sentences and facts:
Sentence 0: Eyal Golan (; born Eyal Biton on April 12, 1971) is an Israeli singer who sings in the Mizrahi style and considered one of the most successful singers of this genre in Israel. Eyal Golan reported the highest income of all singers in Israel in 2011.
  Fact 0.0: Eyal Golan was born Eyal Biton on April 12, 1971.
  Fact 0.1: Eyal Golan is an Israeli singer who sings in the Mizrahi style.
  Fact 0.2: Eyal Golan is considered one of the most successful singers of the Mizrahi genre in Israel.
  Fact 0.3: Eyal Golan reported the highest income of all singers in Israel in 2011.
Sentence 1: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 1.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 1.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 1.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 1.3: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 1.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 1.5: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 1.6: The exact size of Saudi Arabia remains unknown because of the undefined boundaries.
  Fact 1.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 1.8: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 1.9: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 1.10: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 1.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 2: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 2.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 2.1: The four former regions were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 2.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 2.3: Ibn Saud united the four regions into a single state.
  Fact 2.4: Ibn Saud united the regions through a series of conquests beginning in 1902.
  Fact 2.5: The conquests began in 1902 with the capture of Riyadh.
  Fact 2.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 2.7: Saudi Arabia has since been an absolute monarchy.
  Fact 2.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 2.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called "the predominant feature of Saudi culture".
  Fact 2.10: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 2.11: Saudi Arabia is sometimes called "the Land of the Two Holy Mosques".
  Fact 2.12: That name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 2.13: Mecca and Medina are the two holiest places in Islam.
  Fact 2.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 2.15: As of 2013, 20 million people in Saudi Arabia were Saudi nationals.
  Fact 2.16: As of 2013, 8 million people in Saudi Arabia were foreigners.
  Fact 2.17: As of 2017, the population of Saudi Arabia is 33 million.
  Fact 2.18: The state's official language is Arabic.
Sentence 3: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 3.0: Israel is a sovereign state in Western Asia.
  Fact 3.1: The official name of Israel is the State of Israel.
  Fact 3.2: Israel is situated in the Middle East.
  Fact 3.3: Israel is at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 3.4: Israel shares a land border with Lebanon to the north.
  Fact 3.5: Israel shares a land border with Syria in the northeast.
  Fact 3.6: Israel shares a land border with Jordan on the east.
  Fact 3.7: Israel shares land borders with the Palestinian territories to the east and west, comprising the West Bank and Gaza Strip, respectively.
  Fact 3.8: The Palestinian territories are claimed by the State of Palestine and are partially controlled by Israel.
  Fact 3.9: Israel shares a land border with Egypt to the southwest.
  Fact 3.10: Israel contains geographically diverse features within its relatively small area.
  Fact 3.11: Tel Aviv is Israel's financial and technology center.
  Fact 3.12: Jerusalem is both the self-designated capital and the most populous individual city under Israel's governmental administration.
  Fact 3.13: Israeli sovereignty over Jerusalem is internationally unrecognized.

Retrieved items:
<item 1>
Tzelafon
Tzelafon () is a moshav in central Israel. Located to the north of Beit Shemesh, it falls under the jurisdiction of Mateh Yehuda Regional Council. In it had a
population of .
</item 1>

<item 2>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 2>

<item 3>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 3>

<item 4>
Eyal Golan
Eyal Golan (; born Eyal Biton on April 12, 1971) is an Israeli singer who sings in the Mizrahi style and considered one of the most successful singers of this
genre in Israel. Eyal Golan reported the highest income of all singers in Israel in 2011.
</item 4>

<item 5>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 5>

<item 6>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 6>

<item 7>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 7>

<item 8>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 8>

<item 9>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 9>

<item 10>
Ami'oz
Ami'oz () is a moshav in southern Israel. Located in the Hevel Eshkol area of the north-western Negev desert near the border with the Gaza Strip, it falls under
the jurisdiction of Eshkol Regional Council. In it had a population of .
</item 10>
=== END ITEM id=bddbf5bb0c59d025 ===

=== ITEM id=cc3957609705e0f7 ===
Gold sentences and facts:
Sentence 0: The Bacchanal of the Andrians is an oil painting by Titian. It is signed ".[aciebat]" and is dated to 1523–1526.
  Fact 0.0: The Bacchanal of the Andrians is an oil painting by Titian.
  Fact 0.1: The Bacchanal of the Andrians is signed ".[aciebat]".
  Fact 0.2: The Bacchanal of the Andrians is dated to 1523–1526.
Sentence 1: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 1.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 1.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 1.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 1.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 1.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 1.5: The London plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 1.6: Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664.
  Fact 1.7: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 1.8: The plague of 1576–77 killed 50,000 in Venice, almost a third of the population.
  Fact 1.9: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 1.10: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 1.11: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 1.12: Over 60% of Norway's population died in 1348–50.
  Fact 1.13: The last plague outbreak ravaged Oslo in 1654.
Sentence 2: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 2.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 2.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 2.2: Philip II of Spain was so impressed by the painting that he commissioned a second version in 1567.
  Fact 2.3: The second version was made for the basilica at El Escorial.

Retrieved items:
<item 1>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 1>

<item 2>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 2>

<item 3>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 3>

<item 4>
The Bacchanal of the Andrians
The Bacchanal of the Andrians is an oil painting by Titian. It is signed ".[aciebat]" and is dated to 1523–1526.
</item 4>

<item 5>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 5>

<item 6>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 6>

<item 7>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 7>

<item 8>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 8>

<item 9>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 9>

<item 10>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 10>
=== END ITEM id=cc3957609705e0f7 ===

=== ITEM id=db694b87686c0970 ===
Gold sentences and facts:
Sentence 0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
  Fact 0.0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States.
  Fact 0.1: WDXQ is currently owned by John Timms.
  Fact 0.2: WDXQ is owned through its licensee, Central Georgia Radio LLC.
  Fact 0.3: WDXQ's programming is duplicated by FM translator W244CL.
  Fact 0.4: FM translator W244CL operates at 96.7 MHz.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 1.1: Fort Hill is a National Historic Landmark.
  Fact 1.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 1.3: Fort Hill was the home of John C. Calhoun from 1825 to 1850.
  Fact 1.4: John C. Calhoun was a leading national politician of his period.
  Fact 1.5: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 2: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 2.0: Clemson University is located in Clemson and has 23,406 students.
  Fact 2.1: University of South Carolina is located in Columbia and has 34,618 students.
  Fact 2.2: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 2.3: University of South Carolina's school colors are Garnet and Black.
  Fact 2.4: Clemson University's nickname is Tigers.
  Fact 2.5: University of South Carolina's nickname is Gamecocks.
  Fact 2.6: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 2.7: University of South Carolina's mascot is Cocky.
  Fact 2.8: Clemson University has 5 national championships.
  Fact 2.9: University of South Carolina has 10 national championships.
Sentence 3: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 3.0: In March's Super Tuesday, Kerry won decisive victories in the California primary.
  Fact 3.1: In March's Super Tuesday, Kerry won decisive victories in the Connecticut primary.
  Fact 3.2: In March's Super Tuesday, Kerry won decisive victories in the Georgia primary.
  Fact 3.3: In March's Super Tuesday, Kerry won decisive victories in the Maryland primary.
  Fact 3.4: In March's Super Tuesday, Kerry won decisive victories in the Massachusetts primary.
  Fact 3.5: In March's Super Tuesday, Kerry won decisive victories in the New York primary.
  Fact 3.6: In March's Super Tuesday, Kerry won decisive victories in the Ohio primary.
  Fact 3.7: In March's Super Tuesday, Kerry won decisive victories in the Rhode Island primary.
  Fact 3.8: In March's Super Tuesday, Kerry won decisive victories in the Minnesota caucuses.
  Fact 3.9: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 3.10: Dean won his home state of Vermont even though he had withdrawn from the race.
  Fact 3.11: Edwards finished only slightly behind Kerry in Georgia.
  Fact 3.12: Edwards failed to win a single state other than South Carolina.
  Fact 3.13: Edwards chose to withdraw from the presidential race.
  Fact 3.14: Sharpton followed Edwards' withdrawal a couple weeks later.
  Fact 3.15: Kuninch did not leave the race officially until July.

Retrieved items:
<item 1>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 1>

<item 2>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 2>

<item 3>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 3>

<item 4>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 4>

<item 5>
UConn Huskies women's basketball
UConn owns the two longest winning streaks, any gender, in college basketball history. The longest streak, 111 straight wins, started with a win against
Creighton on November 23, 2014, and ended on March 31, 2017 when a buzzer - beater at the end of the overtime caused a loss in the 2017 NCAA Final Four by
Mississippi State. The second streak counts 90 consecutive wins, including two undefeated seasons (2008 -- 09 and 2009 -- 10), and was delimited by two losses
against Stanford, the first on April 6, 2008 in the National Semifinals of the NCAA Tournament, and the second -- three seasons later -- on December 19, 2010.
</item 5>

<item 6>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 6>

<item 7>
Wellington High School (Texas)
Wellington High School is a public high school located in the city of Wellington, Texas, in Collingsworth County, United States and classified as a 2A school by
the UIL. It is a part of the Wellington Independent School District located in south central Collingsworth County. In 2015, the school was rated "Met Standard"
by the Texas Education Agency.
</item 7>

<item 8>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 8>

<item 9>
Fort Davis, Texas
Fort Davis has the highest elevation above sea level of any county seat in Texas; the elevation is 5,050 feet.
</item 9>

<item 10>
WGFX
WGFX is a radio station broadcasting on the FM band at 104.5 MHz licensed to the city of Gallatin, Tennessee, but serving the Nashville market as a whole. It is
currently branded as 104.5 The Zone, broadcasting a sports talk format. It is owned by Cumulus Media and operates out of studios in Nashville's Music Row
district. Its transmitter is located just north of downtown Nashville.
</item 10>

<item 11>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 11>

<item 12>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 12>

<item 13>
Duffield, Virginia
Duffield is a town in Scott County, Virginia, United States. The population was 91 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol (VA)
Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the "Tri-Cities"
region.
</item 13>

<item 14>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 14>

<item 15>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 15>

<item 16>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 16>

<item 17>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 17>

<item 18>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 18>

<item 19>
WTKX-FM
WTKX-FM (101.5 FM, "TK101") is an active rock music formatted radio station licensed to serve Pensacola, Florida. The broadcast area reaches far into northwest
Florida, nearly all of southwest Alabama and as far as Gulfport, Mississippi.
</item 19>

<item 20>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 20>

<item 21>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 21>

<item 22>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 22>

<item 23>
WNEC-FM
WNEC-FM (91.7 FM) is a radio station licensed to serve Henniker, New Hampshire. The station is owned by New England College. It airs a college radio format.
</item 23>

<item 24>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 24>

<item 25>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 25>

<item 26>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 26>

<item 27>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 27>

<item 28>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 28>

<item 29>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 29>

<item 30>
2012 NCAA Division I Men's Basketball Tournament
Kentucky defeated Kansas 67 - 59 to win their first national championship since Tubby Smith led the team there in 1998. This was Calipari's first national
championship in four trips to the Final Four, having previously gone there with Kentucky in 2011, Memphis in 2008 and Massachusetts in 1996.
</item 30>

<item 31>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 31>

<item 32>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 32>

<item 33>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 33>

<item 34>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 34>

<item 35>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 35>

<item 36>
University of Notre Dame
The television station, NDtv, grew from one show in 2002 to a full 24-hour channel with original programming by September 2006. WSND-FM serves the student body
and larger South Bend community at 88.9 FM, offering students a chance to become involved in bringing classical music, fine arts and educational programming,
and alternative rock to the airwaves. Another radio station, WVFI, began as a partner of WSND-FM. More recently, however, WVFI has been airing independently and
is streamed on the Internet.
</item 36>

<item 37>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 37>

<item 38>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 38>

<item 39>
WADK
WADK (1540 AM) is a radio station licensed to serve Newport, Rhode Island. The station is owned by 3G Broadcasting, Inc. It airs a News/Talk format, with Jazz
airing each weekend and local high school football and Salve Regina University college football home games during the autumn.
</item 39>

<item 40>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 40>

<item 41>
Doe Hill, Virginia
Doe Hill is an unincorporated community in Highland County, Virginia, United States. Doe Hill is located southwest of the border with West Virginia on State
Route 654. Doe Hill has a post office with ZIP code 24433. The community was named for the great number of does that could be seen in the nearby hills in
earlier times.
</item 41>

<item 42>
Roxbury High Fort
Roxbury High Fort is a historic fort site on Beech Glen Street at Fort Avenue in the Roxbury neighborhood of Boston, Massachusetts. The site now contains a
small park and the Cochituate Standpipe, also known as Fort Hill Tower, built in 1869. The fort site was added to the National Register of Historic Places in
1973. The site inspired the name of the Fort Hill neighborhood which surrounds the area of the High Fort.
</item 42>

<item 43>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 43>

<item 44>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 44>

<item 45>
WWPT
WWPT (90.3 FM, "Wrecker Radio") is a high school radio station licensed to serve Westport, Connecticut. The station is owned by Staples High School and licensed
to the Westport Board of Education. It airs a high school radio format.
</item 45>

<item 46>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 46>

<item 47>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 47>

<item 48>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 48>

<item 49>
WHOS
WHOS (800 AM, "The Big Talker") is a radio station licensed to serve Decatur, Alabama, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Capstar TX Limited Partnership. WHOS is one of five stations in the Huntsville, Alabama, market owned by iHeartMedia, Inc.. The
station is also simulcast on WBHP at 1230 AM in Huntsville, a 106.5 FM broadcast translator in Huntsville, and on WQRV-HD2 (HD Radio). Its studios are located
in Madison, Alabama and its transmitter is located in West Decatur, Alabama.
</item 49>

<item 50>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 50>
=== END ITEM id=db694b87686c0970 ===

=== ITEM id=c8ef0f9fcbcc6939 ===
Gold sentences and facts:
Sentence 0: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 0.0: Quinn was born in Green Bay, Wisconsin.
  Fact 0.1: Quinn was a realtor.
  Fact 0.2: Quinn served on the Green Bay Common Council.
  Fact 0.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 0.4: Quinn served on the local Board of Education.
  Fact 0.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 0.6: Quinn was a Republican.
Sentence 1: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 1.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 1.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 1.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 1.3: Pulaski High School serves students in grades 9 through 12.
  Fact 1.4: The mascot of Pulaski High School is the Red Raider.
Sentence 2: Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
  Fact 2.0: Pierce Manufacturing is an American manufacturer based in Appleton, Wisconsin.
  Fact 2.1: Pierce Manufacturing makes custom fire and rescue apparatus.
  Fact 2.2: Pierce Manufacturing is a wholly owned subsidiary of Oshkosh Corporation.
  Fact 2.3: Oshkosh acquired Pierce Manufacturing in 1996.
  Fact 2.4: Pierce Manufacturing is currently the largest fire apparatus company in the world.
  Fact 2.5: Pierce Manufacturing was founded in 1913 by Humphrey Pierce and his son Dudley.
  Fact 2.6: Pierce Manufacturing was founded as the Pierce Auto Body Works Inc.
  Fact 2.7: The company initially concentrated on building custom truck bodies for the Ford Model T.
  Fact 2.8: The first Pierce production facility was designed in 1917.
  Fact 2.9: The first Pierce production facility was enlarged in 1918 by architect Wallace W. DeLong.
  Fact 2.10: From the 1960s to the early 1980s, Pierce was primarily known for building custom bodies on commercial and other manufacturers' custom chassis.
  Fact 2.11: During that period, Pierce was considered an original equipment manufacturer (OEM).
Sentence 3: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 3.0: John C. Petersen was born on November 2, 1842.
  Fact 3.1: John C. Petersen died on July 10, 1887.
  Fact 3.2: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 3.3: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 3.4: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 3.5: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 3.6: John C. Petersen was re-elected even though he was opposed by a Democrat.

Retrieved items:
<item 1>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 1>

<item 2>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 2>

<item 3>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 3>

<item 4>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 4>

<item 5>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 5>

<item 6>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 6>

<item 7>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 7>

<item 8>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 8>

<item 9>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 9>

<item 10>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 10>
=== END ITEM id=c8ef0f9fcbcc6939 ===
