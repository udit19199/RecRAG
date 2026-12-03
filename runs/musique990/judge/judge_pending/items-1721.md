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

=== ITEM id=8fa67353587fd14d ===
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
Xbox One system software
The Xbox One system software, sometimes called the Xbox OS, is the operating system for the eighth-generation home video game console, Xbox One. It is a
Microsoft Windows-based operating system using the Hyper-V virtual machine monitor and contains separate operating systems for games and applications that can
run on the console. It is located on the internal HDD for day-to-day usage, while also being duplicated on the internal NAND storage of the console for recovery
purposes and factory reset functionality.
</item 1>

<item 2>
The Rachel Maddow Show
The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday
through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It
is based on her former radio show of the same name. The show debuted on September 8, 2008.
</item 2>

<item 3>
Windows Server 2016
Windows Server 2016 is a server operating system developed by Microsoft as part of the Windows NT family of operating systems, developed concurrently with
Windows 10. The first early preview version (Technical Preview) became available on 1 October 2014 together with the first technical preview of System Center.
Windows Server 2016 was released on 26 September 2016 at Microsoft's Ignite conference and became generally available on 12 October 2016.
</item 3>

<item 4>
Hyper-V
Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64
systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of
Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
</item 4>

<item 5>
Microsoft Windows version history
Microsoft Windows was announced by Bill Gates on November 10, 1983. Microsoft introduced Windows as a graphical user interface for MS - DOS, which had been
introduced a couple of years earlier. In the 1990s, the product line evolved from an operating environment into a fully complete, modern operating system over
two lines of development, each with their own separate codebase.
</item 5>

<item 6>
Windows Server 2012
Unlike its predecessor, Windows Server 2012 has no support for Itanium - based computers, and has four editions. Various features were added or improved over
Windows Server 2008 R2 (with many placing an emphasis on cloud computing), such as an updated version of Hyper - V, an IP address management role, a new version
of Windows Task Manager, and ReFS, a new file system. Windows Server 2012 received generally good reviews in spite of having included the same controversial
Metro - based user interface seen in Windows 8.
</item 6>

<item 7>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 7>

<item 8>
Windows NT
Windows NT is a family of operating systems produced by Microsoft, the first version of which was released on July 27, 1993. It is a processor-independent,
multiprocessing and multi-user operating system.
</item 8>

<item 9>
MS-DOS
MS - DOS (/ ˌɛmˌɛsˈdɒs / em - ess - DOSS; acronym for Microsoft Disk Operating System) is an operating system for x86 - based personal computers mostly
developed by Microsoft. Collectively, MS - DOS, its rebranding as IBM PC DOS, and some operating systems attempting to be compatible with MS - DOS, are
sometimes referred to as ``DOS ''(which is also the generic acronym for disk operating system). MS - DOS was the main operating system for IBM PC compatible
personal computers during the 1980s and the early 1990s, when it was gradually superseded by operating systems offering a graphical user interface (GUI), in
various generations of the graphical Microsoft Windows operating system.
</item 9>

<item 10>
Windows Server 2012
Specification Windows Server 2012 Windows Server 2008 R2 Physical processors 64 64 Logical processors when Hyper - V is disabled 640 256 Logical processors when
Hyper - V is enabled 320 64 Memory 4 TB 2 TB Failover cluster nodes (in any single cluster) 64 16
</item 10>
=== END ITEM id=8fa67353587fd14d ===

=== ITEM id=7dce3f3f57084690 ===
Gold sentences and facts:
Sentence 0: Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records in the academic, political, social media, literature and cultural worlds in Indonesia.
  Fact 0.0: Denny Januar Ali is known as Denny JA.
  Fact 0.1: Denny JA was born on 4 January 1963.
  Fact 0.2: Denny JA was born in Palembang, South Sumatra.
  Fact 0.3: Denny JA is an intellectual entrepreneur.
  Fact 0.4: Denny JA is a best-selling author.
Sentence 1: The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential as a military base to both the Allies and the Japanese.
  Fact 1.0: Denny JA holds records in the academic world in Indonesia.
  Fact 1.1: Denny JA holds records in the political world in Indonesia.
  Fact 1.2: Denny JA holds records in the social media world in Indonesia.
  Fact 1.3: Denny JA holds records in the literature world in Indonesia.
  Fact 1.4: Denny JA holds records in the cultural world in Indonesia.

Retrieved items:
<item 1>
Battle of Mojkovac
The Battle of Mojkovac was a World War I battle fought between 6 January and 7 January 1916 near Mojkovac, Montenegro, between the armies of Austria-Hungary and
Montenegro. It ended with a Montenegrin Pyrrhic victory.
</item 1>

<item 2>
Battle of Long Island
The Battle of Long Island is also known as the Battle of Brooklyn and the Battle of Brooklyn Heights. It was fought on August 27, 1776 and was the first major
battle of the American Revolutionary War to take place after the United States declared its independence on July 4, 1776. It was a victory for the British Army
and the beginning of a successful campaign that gave them control of the strategically important city of New York. In terms of troop deployment and fighting, it
was the largest battle of the entire war.
</item 2>

<item 3>
Umayyad Caliphate
Conflicts over Uthman's policies led to his murder in 656. Ali, the cousin and son - in - law of Muhammad, became caliph and moved his capital from Medina to
Kufa. He soon met with resistance from several factions, especially from Muawiyah, the governor of Syria, who wanted Uthman's murderers arrested. Muhammad's
wife, Aisha, and two companions of Muhammad, Talhah and Al - Zubayr, supported this demand. The conflict resulted in the First Fitna (``civil war '') from 656
until 661. Ali was victorious against Aisha in the Battle of the Camel in 656 but the Battle of Siffin (July 657) against Muawiyah was inconclusive. Ali's
position als Caliph was weakened when he first agreed to an arbitration but then refused to accept the verdict, that both Ali and Muawiyah should step down and
a new Caliph be chosen. In 661, the most vociferous opponents of the arbitration, the Kharijites, tried to kill both rivals; while Ali was killed, the attempt
on Muawiyah failed.
</item 3>

<item 4>
Partition of India
Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete
assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue
orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures
to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the
partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was
reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the
partition, to which Gandhi wrote the reply: "Have I ever opposed you?
</item 4>

<item 5>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 5>

<item 6>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi, whose 81 - year - old Mughal ruler, Bahadur Shah Zafar, they declared the
Emperor of Hindustan. Soon, the rebels had also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came
rapidly as well. With help from reinforcements, Kanpur was retaken by mid-July 1857, and Delhi by the end of September. However, it then took the remainder of
1857 and the better part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company
controlled India -- Bengal province, the Bombay Presidency, and the Madras Presidency -- remained largely calm. In the Punjab, the Sikh princes crucially helped
the British by providing both soldiers and support.
</item 6>

<item 7>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 7>

<item 8>
Battle of Leuven (1831)
The Battle of Leuven was a battle of the Ten Days' Campaign during the Belgian Revolution. The battle took place on 12 August and officially ended on 13 August
1831. The Dutch army defeated the Belgian rebels, but were forced to withdraw in order to avoid war with France, as a large French army under Maréchal Gérard
had crossed the border to support the Belgian rebels. They concluded a truce with the Belgians, allowing them to take the city for a few hours on 13 August.
</item 8>

<item 9>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 9>

<item 10>
Ali
Ali was born inside the sacred sanctuary of the Kaaba in Mecca, the holiest place in Islam, to Abu Talib and Fatimah bint Asad. He was the first male who
accepted Islam, and, according to some authors, the first Muslim. Ali protected Muhammad from an early age and took part in almost all the battles fought by the
nascent Muslim community. After migrating to Medina, he married Muhammad's daughter Fatimah. He was appointed caliph by Muhammad's companions in 656, after
Caliph Uthman ibn Affan was assassinated. Ali's reign saw civil wars and in 661, he was attacked and assassinated by a Kharijite while praying in the Great
Mosque of Kufa, being martyred two days later.Ali is important to both Shias and Sunnis, politically and spiritually. The numerous biographical sources about
Ali are often biased according to sectarian lines, but they agree that he was a pious Muslim, devoted to the cause of Islam and a just ruler in accordance with
the Qur'an and the Sunnah.
</item 10>

<item 11>
Indian Rebellion of 1857
Almost from the moment the first sepoys mutinied in Meerut, the nature and the scope of the Indian Rebellion of 1857 has been contested and argued over.
Speaking in the House of Commons in July 1857, Benjamin Disraeli labelled it a 'national revolt' while Lord Palmerston, the Prime Minister, tried to downplay
the scope and the significance of the event as a 'mere military mutiny'. Reflecting this debate, an early historian of the rebellion, Charles Ball, used the
word mutiny in his title, but labelled it a 'struggle for liberty and independence as a people' in the text. Historians remain divided on whether the rebellion
can properly be considered a war of Indian independence or not, although it is popularly considered to be one in India. Arguments against include:
</item 11>

<item 12>
Battle of the Monongahela
The Battle of the Monongahela (also known as the Battle of Braddock's Field and the Battle of the Wilderness) took place on 9 July 1755, at the beginning of the
French and Indian War, at Braddock's Field in what is now Braddock, Pennsylvania, east of Pittsburgh. A British force under General Edward Braddock, moving to
take Fort Duquesne, was defeated by a force of French and Canadian troops under Captain Daniel Liénard de Beaujeu with its American Indian allies.
</item 12>

<item 13>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 13>

<item 14>
Bahadur Shah Zafar
Mirza Abu Zafar Sirajuddin Muhammad Bahadur Shah Zafar (24 October 1775 -- 7 November 1862) was the last Mughal emperor. He was the second son of Akbar ll of
and became the successor to his father, Akbar II, upon his death on 28 September 1837. He was a nominal Emperor, as the Mughal Empire existed in name only and
his authority was limited only to the city of Delhi (Shahjahanabad). Following his involvement in the Indian Rebellion of 1857, the British exiled him to
Rangoon in British - controlled Burma, after convicting him on conspiracy charges.
</item 14>

<item 15>
Battle of Baguio (1945)
The Battle of Baguio (Filipino: "Labanan sa Baguio" Ilocano: "Gubat ti Baguio") occurred between 21 February and 26 April 1945, and was part of the greater
Luzon campaign during the Allied liberation of the Philippines at the end of World War II. During the battle, American and Philippine forces recaptured the city
of Baguio on the island of Luzon from a Japanese occupation force. One of the last tank engagements of the Philippine campaign took place during the battle.
Baguio later became the scene of the final surrender of Japanese forces in the Philippines in September 1945.
</item 15>

<item 16>
Umayyad Caliphate
The conflict was arduous and bloody, and the Arab army even suffered a major defeat at the Battle of Marj Ardabil in 730. Marwan ibn Muhammad, the future Marwan
II, finally ended the war in 737 with a massive invasion that is reported to have reached as far as the Volga, but the Khazars remained unsubdued.
</item 16>

<item 17>
Battle of Badr
Battle of Badr Part of the Muslim - Quraish Wars Scene from Siyer - i Nebi, Hamza and Ali leading the Muslim armies at Badr. The writing is Ottoman Naskh. Date
13 March 624 CE / 17 Ramadan, 2 AH Location At the wells of Badr, 70 mi (110 km) southwest of Medina Result Decisive Muslim victory Belligerents Muslims of
Medina Quraish of Mecca Commanders and leaders Muhammad Hamza ibn Abd al - Muttalib Ali ibn Abi Talib Abu - Bakr Umar ibn Al - Khattab Abu Jahl ⱶ Utba ibn
Rabi'ah ⱶ Umayyah ibn Khalaf ⱶ Hind al - Hunnud Strength 313 infantry and cavalry: 2 horses and 70 camels 950 infantry and cavalry: 100 horses and 170 camels
Casualties and losses 14 killed 70 killed, 70 prisoners
</item 17>

<item 18>
Battle of Balanjar (650s)
The Battle of Balanjar was a battle that took place during the First Khazar-Arab War between the armies of the Khazar Khaganate and the Caliphate, whose
commanding general was Abd ar-Rahman ibn Rabiah.
</item 18>

<item 19>
Battle of Aspromonte
The Battle of Aspromonte, also known as The Day of Aspromonte (in Italian: "La Giornata dell'Aspromonte"), was a battle that took place on 29 August 1862, and
was an inconclusive episode of the Italian unification process. The battle is named after the mountain Aspromonte in southern Italy, which is near the place
where the battle occurred. In the battle, the Royal Italian Army defeated Giuseppe Garibaldi's army of volunteers, who were marching from Sicily towards Rome,
with the intent of annexing it into the Kingdom of Italy. In the battle, which took place a few kilometers from Gambarie, Garibaldi was wounded and taken as
prisoner.
</item 19>

<item 20>
Battle of Uhud
The battle was fought on Saturday, 22 December 624 (7 Shawwal AH 3 in the Islamic calendar) at the valley located in front of Mount Uhud. It occurred between a
force from the Muslim community of Medina led by the Islamic prophet Muhammad, and a force led by Abu Sufyan ibn Harb from Mecca, the town from which many of
the Muslims had previously emigrated. The Battle of Uhud was the second military encounter between the Meccans and the Muslims, preceded by the Battle of Badr
in 624, where a small Muslim army had defeated a larger Meccan army.
</item 20>

<item 21>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 21>

<item 22>
Jibrell Ali Salad
President Jibrell Ali Salaad was born 1939 in Laasqoray in Sanaag region of Somalia. His full name is Jibrell Ali Salaad Aadan Garaad Awl. He is a member of the
Warsangeli Royal family, one of the oldest royal dynasties in Somalia which dates back to the 13th century.
</item 22>

<item 23>
American Revolutionary War
Date April 19, 1775 -- September 3, 1783 (8 years, 4 months and 15 days) Ratification effective: May 12, 1784 (9 years and 23 days) Location Eastern North
America, Caribbean Sea, Indian subcontinent, Africa, the Atlantic Ocean, and the Indian Ocean Result Allied victory: Peace of Paris British recognition of
American independence End of the First British Empire British retention of Canada and Gibraltar Territorial changes Great Britain cedes to the United States the
area east of the Mississippi River and south of the Great Lakes and St. Lawrence River Great Britain cedes East Florida, West Florida, and Menorca to Spain
Great Britain cedes Tobago and Senegal to France Dutch Republic cedes Negapatnam to Great Britain
</item 23>

<item 24>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 24>

<item 25>
Indian Rebellion of 1857
The rebellion began on 10 May 1857 in the form of a mutiny of sepoys of the Company's army in the garrison town of Meerut, 40 miles northeast of Delhi (now Old
Delhi). It then erupted into other mutinies and civilian rebellions, chiefly in the upper Gangetic plain and central India, though incidents of revolt also
occurred farther north and east. The rebellion posed a considerable threat to British power in that region, and was contained only with the rebels' defeat in
Gwalior on 20 June 1858. On 1 November 1858, the British granted amnesty to all rebels not involved in murder, though they did not declare the hostilities
formally to have ended until 8 July 1859.
</item 25>

<item 26>
Battle of Alexandria
The Battle of Alexandria or Battle of Canope, fought on 21 March 1801 between the French army under General Menou and the British expeditionary corps under Sir
Ralph Abercromby, took place near the ruins of Nicopolis, on the narrow spit of land between the sea and Lake Abukir, along which the British troops had
advanced towards Alexandria after the actions of Abukir on 8 March and Mandora on 13 March.
</item 26>

<item 27>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 27>

<item 28>
Battle of Grandson
The Battle of Grandson, which took place on 2 March 1476, was part of the Burgundian Wars, and resulted in a major defeat for Charles the Bold, Duke of
Burgundy, at the hands of the Swiss.
</item 28>

<item 29>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 29>

<item 30>
Signing of the United States Declaration of Independence
The signing of the United States Declaration of Independence occurred primarily on August 2, 1776 at the Pennsylvania State House, Independence Hall in
Philadelphia, Pennsylvania. The 56 delegates to the Second Continental Congress represented the 13 former colonies which had declared themselves the ``United
States of America, ''and they endorsed the Declaration of Independence which the Congress had approved on July 4, 1776. The Declaration proclaimed that the
former Thirteen Colonies then at war with Great Britain were now a sovereign, independent nation and thus no longer a part of the British Empire. The signers'
names are grouped by state, with the exception of President of the Continental Congress John Hancock; the states are arranged geographically from north to
south.
</item 30>

<item 31>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 31>

<item 32>
History of India
The empire went into decline thereafter. The Mughals suffered several blows due to invasions from Marathas and Afghans. During the decline of the Mughal Empire,
several smaller states rose to fill the power vacuum and themselves were contributing factors to the decline. In 1737, the Maratha general Bajirao of the
Maratha Empire invaded and plundered Delhi. Under the general Amir Khan Umrao Al Udat, the Mughal Emperor sent 8,000 troops to drive away the 5,000 Maratha
cavalry soldiers. Baji Rao, however, easily routed the novice Mughal general and the rest of the imperial Mughal army fled. In 1737, in the final defeat of
Mughal Empire, the commander-in-chief of the Mughal Army, Nizam-ul-mulk, was routed at Bhopal by the Maratha army. This essentially brought an end to the Mughal
Empire. In 1739, Nader Shah, emperor of Iran, defeated the Mughal army at the Battle of Karnal.
</item 32>

<item 33>
Purna Swaraj
The Congress regularly observed 26 January as the Independence Day of India -- commemorating those who campaigned for Indian independence. In 1947, the British
agreed to transfer power and political finesse to India, and 15 August became the official Independence Day. However, the new Constitution of India, as drafted
and approved by the Constituent Assembly, was mandated to take effect on 26 January 1950, to commemorate the 1930 declaration. On that day in 1950, India became
a republic. 26 January is now celebrated as Republic Day of India every year.
</item 33>

<item 34>
Battle of Zenta
The Battle of Zenta or Battle of Senta, fought on 11 September 1697 just south of Zenta (Serbian: Senta; then part of the Ottoman Empire; today in Serbia), on
the east side of the Tisa river, was a major engagement in the Great Turkish War (1683–1699) and one of the most decisive defeats in Ottoman history. In a
surprise attack, Habsburg Imperial forces routed the Ottoman army which was crossing the river. At the cost of a few hundred losses, the Habsburg forces
inflicted thousands of casualties on the Ottomans, dispersed the remainder and captured the Ottoman treasure. As an immediate consequence, the Ottoman Empire
lost control over Banat, while in the long run, the Habsburg victory at Zenta was the last decisive step that forced the Ottoman Empire into the Treaty of
Karlowitz (1699), ending the Ottoman control of large parts of Central Europe.
</item 34>

<item 35>
Battle of Palembang
The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch
Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on
Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential
as a military base to both the Allies and the Japanese.
</item 35>

<item 36>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 36>

<item 37>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 37>

<item 38>
Battle of Bassano
The Battle of Bassano was fought on 8 September 1796, during the French Revolutionary Wars, in the territory of the Republic of Venice, between a French army
under Napoleon Bonaparte and Austrian forces led by Count Dagobert von Wurmser. The engagement occurred during the second Austrian attempt to raise the Siege of
Mantua. It was a French victory, however it was the last battle in Napoleon's perfect military career as two months later he would be defeated at the Second
Battle of Bassano, ending his victorious streak. The Austrians abandoned their artillery and baggage, losing supplies, cannons, and battle standards to the
French.
</item 38>

<item 39>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 39>

<item 40>
United States Declaration of Independence
The Declaration was passed on July 2 with no opposing votes. A committee of five had drafted it to be ready when Congress voted on independence. John Adams, a
leader in pushing for independence, had persuaded the committee to select Thomas Jefferson to compose the original draft of the document, which Congress edited
to produce the final version. The Declaration was a formal explanation of why Congress had voted on July 2 to declare independence from Great Britain, more than
a year after the outbreak of the American Revolutionary War. Adams wrote to his wife Abigail, ``The Second Day of July 1776, will be the most memorable Epocha,
in the History of America ''-- although Independence Day is actually celebrated on July 4, the date that the wording of the Declaration of Independence was
approved.
</item 40>

<item 41>
Siege of Germanicia
The Siege of Germanicia or Marash was led by Muslim forces of the Rashidun Caliphate during their campaigns in Anatolia in 638. The city surrendered without
much bloodshed. This expedition is important because it marks the end of the military career of the legendary Arab Muslim general Khalid ibn Walid, who was
dismissed from the army a few months after his return from the expedition.
</item 41>

<item 42>
Battle of Vĩnh Yên
The Battle of Vĩnh Yên (), also called Tran Hung Dao Campaign by Vietminh, which occurred from 13 to 17 January 1951, was a major engagement in the First
Indochina War between the French Union and the Việt Minh. The French Union forces, led by World War II hero Jean de Lattre de Tassigny, inflicted a decisive
defeat on the Việt Minh forces, which were commanded by Võ Nguyên Giáp. The victory marked a turn in the tide of the war, which was previously characterized by
a number of Việt Minh victories.
</item 42>

<item 43>
Independence Day (United States)
Coincidentally, both John Adams and Thomas Jefferson, the only signers of the Declaration of Independence later to serve as Presidents of the United States,
died on the same day: July 4, 1826, which was the 50th anniversary of the Declaration. Although not a signer of the Declaration of Independence, James Monroe,
another Founding Father who was elected as President, also died on July 4, 1831. He was the third President in a row who died on the anniversary of
independence. Calvin Coolidge, the 30th President, was born on July 4, 1872; so far he is the only U.S. President to have been born on Independence Day.
</item 43>

<item 44>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi and declared its 81 - year - old Mughal ruler, Bahadur Shah Zafar, as Emperor
of Hindustan. Soon, they also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came rapidly as well.
With help from reinforcements, Kanpur was retaken by mid-July 1857 and Delhi by the end of September. Even so, it then took the remainder of 1857 and the better
part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company - controlled India -- the
Bengal Presidency, the Bombay Presidency and the Madras Presidency -- remained largely calm. In the Punjab, the Sikhs crucially helped the British by providing
both soldiers and support.
</item 44>

<item 45>
Battle of Contreras
The Battle of Contreras, also known as the Battle of Padierna, took place on 19–20 August 1847, in the final encounters of the Mexican–American War. In the
Battle of Churubusco, fighting continued the following day.
</item 45>

<item 46>
Ben Ali Stakes
The Ben Ali Stakes is an American race for thoroughbred horses run in the Spring of each year at Keeneland Race Course in Lexington, Kentucky. For 4-year-olds
and up, it is a Grade III event set at a distance of one mile and one eighth mile on the dirt. In its 87th running in 2017, it currently offers a purse of
$200,000.
</item 46>

<item 47>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 47>

<item 48>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 48>

<item 49>
Battle of Rich Mountain
The Battle of Rich Mountain took place on July 11, 1861, in Randolph County, Virginia (now West Virginia) as part of the Operations in Western Virginia Campaign
during the American Civil War.
</item 49>

<item 50>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 50>
=== END ITEM id=7dce3f3f57084690 ===

=== ITEM id=6f8d9775d9e5bfd3 ===
Gold sentences and facts:
Sentence 0: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 0.0: The City of Yuma is a Home Rule Municipality.
  Fact 0.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 0.2: The population of the City of Yuma was 3,524 at the 2010 census.
Sentence 1: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 1.0: The Tucson metro area is served by many local television stations.
  Fact 1.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 1.2: The Tucson DMA has 433,310 homes.
  Fact 1.3: The Tucson DMA's 433,310 homes are 0.39% of the total U.S.
  Fact 1.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 1.5: The major television networks serving Tucson are KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV), and KWBA 58 (The CW).
  Fact 1.6: KUAT-TV 6 is a PBS affiliate.
  Fact 1.7: KUAT-TV 6 is run by the University of Arizona.
  Fact 1.8: KUAS 27 is a sister station of KUAT-TV 6.
  Fact 1.9: KUAS 27 is run by the University of Arizona.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 miles (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 miles (97 km) north of the United States-Mexico border.
  Fact 2.2: The 2010 United States Census puts Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census puts the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona, after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 3.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 3.1: Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 3.2: The library district has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 3.3: The first Yuma Library was a Carnegie library.
  Fact 3.4: The first Yuma Library opened February 24, 1921.
  Fact 3.5: The first Yuma Library opened with 1,053 volumes.
  Fact 3.6: The first Yuma Library had seating for 20 persons.
  Fact 3.7: The Yuma Carnegie Library is located in Sunset Park.
  Fact 3.8: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 3.9: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 3.10: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.

Retrieved items:
<item 1>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 1>

<item 2>
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 2>

<item 3>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 3>

<item 4>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 4>

<item 5>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 5>

<item 6>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 6>

<item 7>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 7>

<item 8>
Branford Price Millar Library
The Branford Price Millar Library is the library of Portland State University (PSU) in Portland, Oregon, United States. Built in 1968, the academic library was
doubled in size in 1991 and houses over 1 million volumes. The five-story building is located on the school's campus on the South Park Blocks in Downtown
Portland and is the largest academic library in the Portland area.
</item 8>

<item 9>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 9>

<item 10>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 10>
=== END ITEM id=6f8d9775d9e5bfd3 ===
