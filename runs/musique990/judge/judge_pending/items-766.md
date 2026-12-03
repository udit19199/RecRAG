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

This file has 5 items.

=== ITEM id=7c2c440ba284bb89 ===
Gold sentences and facts:
Sentence 0: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 0.0: The county motto is 'Where Illinois Began.'
  Fact 0.1: The county motto is due to the county's role in the state's history.
  Fact 0.2: The county contains the historically important village of Kaskaskia.
  Fact 0.3: Kaskaskia was Illinois's first capital.
Sentence 1: Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
  Fact 1.0: Richard Brantley York was born January 3, 1805.
  Fact 1.1: Richard Brantley York died October 7, 1891.
  Fact 1.2: Richard Brantley York was a Methodist minister and educator.
  Fact 1.3: Richard Brantley York was best known for founding the institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina.
  Fact 1.4: Richard Brantley York served as president of Union Institute Academy.
  Fact 1.5: Richard Brantley York founded six schools overall.
Sentence 2: WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
  Fact 2.0: WLUJ is a Christian radio station licensed to Springfield, Illinois.
  Fact 2.1: WLUJ broadcasts on 89.7 MHz FM.
  Fact 2.2: WLUJ is owned by Cornerstone Community Radio.
Sentence 3: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 3.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 3.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 3.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 3.3: The settlement's first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 3.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 3.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 3.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 3.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 3.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 3.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 3.10: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity.
  Fact 3.11: Springfield, Illinois sought to emulate Springfield, Massachusetts.
  Fact 3.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 3.13: Kaskaskia continued as the first capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 3.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 3.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 3.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 3.17: Abraham Lincoln and his associates were nicknamed the 'Long Nine.'
  Fact 3.18: The Long Nine had a combined height of 54 feet (16 m).

Retrieved items:
<item 1>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 1>

<item 2>
Brantley York
Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the
institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
</item 2>

<item 3>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 3>

<item 4>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 4>

<item 5>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 5>

<item 6>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 6>

<item 7>
Charleston, South Carolina
Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the
post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more
easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations,
to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market
workers, and laborers.
</item 7>

<item 8>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 8>

<item 9>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 9>

<item 10>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 10>
=== END ITEM id=7c2c440ba284bb89 ===

=== ITEM id=f7dc620a09b111ac ===
Gold sentences and facts:
Sentence 0: A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
  Fact 0.0: A Day in the Life is an album by Jane Siberry, released in 1997.
  Fact 0.1: A Day in the Life was the second release on Jane Siberry's own Sheeba Records label.
  Fact 0.2: Jane Siberry left Reprise before the release of A Day in the Life on Sheeba Records.
Sentence 1: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI Records in 2006.
  Fact 1.0: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto.
  Fact 1.1: Gavin Bradley has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry.
  Fact 1.2: Gavin Bradley's work fuses acoustic and electronic elements.
  Fact 1.3: Gavin Bradley's work is identifiable by its signature "warm" piano sound.
  Fact 1.4: Gavin Bradley's work features live strings mixed with filtered synthesizers and other electronic manipulations.
  Fact 1.5: Besides production, Gavin Bradley is a solo recording artist.
  Fact 1.6: Gavin Bradley's debut album 'Deep Freeze' was released on UMI Records in 2006.
Sentence 2: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 2.0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 2.1: Casa Loma is now a historic house museum and landmark.
  Fact 2.2: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 2.3: The architect of Casa Loma was E. J. Lennox.
  Fact 2.4: E. J. Lennox designed several other city landmarks.
  Fact 2.5: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.

Retrieved items:
<item 1>
Ordinary Day (Dolores O'Riordan song)
"Ordinary Day" is the lead single taken from Dolores O'Riordan's debut album, "Are You Listening?". The single was the most added AAA track on US radio
stations. The single peaked at number two in Italy, number 1 in Croatia and number 10 in Lebanon.
</item 1>

<item 2>
You'll Never Walk Alone
The song is also sung at association football clubs around the world, where it is performed by a massed chorus of supporters on matchday; this tradition began
at Liverpool F.C. after the chart success of the 1963 single of the song by the local Liverpool group Gerry and the Pacemakers.
</item 2>

<item 3>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 3>

<item 4>
Pete Townshend Live BAM 1993
Pete Townshend Live BAM 1993 is a live recording by Pete Townshend. The music was recorded at the Brooklyn Academy of Music, Brooklyn, N.Y., on 7 August 1993
and a double CD released 11 August 2003 by UK company Eel Pie Recording Productions Ltd. The concert took place during Townshend's "Psychoderelict" tour and the
CD features the entire "Psychoderlict" performance as well as selections from Townshend's catalogue.
</item 4>

<item 5>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 5>

<item 6>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 6>

<item 7>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 7>

<item 8>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 8>

<item 9>
Billy Joel
On December 11, 2008, Joel recorded his own rendition of "Christmas in Fallujah" during a concert at Acer Arena in Sydney and released it as a live single in
Australia only. It is the only official release of Joel performing "Christmas in Fallujah", as Cass Dillon sang on the 2007 studio recording and the handful of
times the song was played live in 2007. Joel sang the song throughout his December 2008 tour of Australia.
</item 9>

<item 10>
In My Life
``In My Life ''is a song by the Beatles released on the 1965 album Rubber Soul, and credited to Lennon -- McCartney. The song originated with John Lennon, but
Paul McCartney and Lennon later disagreed over the extent of their respective contribution to that song, specifically the melody. George Martin contributed the
piano solo bridge. It is ranked 23rd on Rolling Stone's`` The 500 Greatest Songs of All Time'' as well as fifth on their list of the Beatles' 100 Greatest
Songs. The song placed second on CBC's 50 Tracks. Mojo magazine named it the best song of all time in 2000.
</item 10>
=== END ITEM id=f7dc620a09b111ac ===

=== ITEM id=870cbe25a2b80d8c ===
Gold sentences and facts:
Sentence 0: Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence of alcohol. Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
  Fact 0.0: Most historians consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty.
  Fact 0.1: Caliph Muawiyah was the first to assert the Umayyads' right to rule on a dynastic principle.
  Fact 0.2: The caliphate of Uthman Ibn Affan (644–656) witnessed the revival of the Umayyad clan.
  Fact 0.3: The caliphate of Uthman Ibn Affan (644–656) witnessed the ascendancy of the Umayyad clan to the corridors of power.
  Fact 0.4: Uthman Ibn Affan was a member of the Umayyad clan.
  Fact 0.5: Uthman placed some trusted members of his clan at prominent and strong positions throughout the state.
  Fact 0.6: Uthman appointed Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor.
  Fact 0.7: The appointment of Marwan ibn al-Hakam created a stir among the Hashimite companions of Muhammad.
  Fact 0.8: Marwan ibn al-Hakam and his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his lifetime.
  Fact 0.9: Uthman appointed his half-brother Walid ibn Uqba as governor of Kufa.
  Fact 0.10: Hashmites accused Walid ibn Uqba of leading prayer while under the influence of alcohol.
  Fact 0.11: Uthman consolidated Muawiyah's governorship of Syria by granting him control over a larger area.
  Fact 0.12: Uthman appointed his foster brother Abdullah ibn Saad as Governor of Egypt.
  Fact 0.13: Uthman never named an heir.
  Fact 0.14: Uthman cannot be considered the founder of a dynasty because he never named an heir.
Sentence 1: Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19 km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
  Fact 1.0: Mu'awiyah introduced postal service.
  Fact 1.1: Abd al-Malik extended postal service throughout his empire.
  Fact 1.2: Walid made full use of the postal service.
  Fact 1.3: Abd al-Malik was an Umayyad Caliph who developed a regular postal service.
  Fact 1.4: Umar bin Abdul-Aziz developed the postal service further by building caravanserais at stages along the Khurasan highway.
  Fact 1.5: Relays of horses were used for the conveyance of dispatches between the caliph and his agents and officials posted in the provinces.
  Fact 1.6: The main highways were divided into stages of 12 miles (19 km) each.
  Fact 1.7: Each stage had horses, donkeys or camels ready to carry the post.
  Fact 1.8: The postal service primarily met the needs of Government officials.
  Fact 1.9: Travellers and their important dispatches were also benefitted by the postal system.
  Fact 1.10: The postal carriages were used for the swift transport of troops.
  Fact 1.11: The postal carriages were able to carry fifty to a hundred men at a time.
  Fact 1.12: Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.

Retrieved items:
<item 1>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 1>

<item 2>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 2>

<item 3>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 3>

<item 4>
Umayyad Caliphate
Ali's son Hasan (the second Imam for the Shias), accepted Muawiyah as Caliph on the condition that he be just to the people and keep them safe and secure, and
that he not establish a dynasty to rule after his death. In spite of the latter condition, this marked the beginning of the Umayyad dynasty, with its capital in
Damascus.
</item 4>

<item 5>
Umayyad Caliphate
Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the
Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
</item 5>

<item 6>
Umayyad Caliphate
Conflicts over Uthman's policies led to his murder in 656. Ali, the cousin and son - in - law of Muhammad, became caliph and moved his capital from Medina to
Kufa. He soon met with resistance from several factions, especially from Muawiyah, the governor of Syria, who wanted Uthman's murderers arrested. Muhammad's
wife, Aisha, and two companions of Muhammad, Talhah and Al - Zubayr, supported this demand. The conflict resulted in the First Fitna (``civil war '') from 656
until 661. Ali was victorious against Aisha in the Battle of the Camel in 656 but the Battle of Siffin (July 657) against Muawiyah was inconclusive. Ali's
position als Caliph was weakened when he first agreed to an arbitration but then refused to accept the verdict, that both Ali and Muawiyah should step down and
a new Caliph be chosen. In 661, the most vociferous opponents of the arbitration, the Kharijites, tried to kill both rivals; while Ali was killed, the attempt
on Muawiyah failed.
</item 6>

<item 7>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 7>

<item 8>
Umayyad Caliphate
Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a
regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for
the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19
km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and
their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry
fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
</item 8>

<item 9>
Mu'awiya ibn Hisham
Mu'awiya ibn Hisham () was an Arab general, the son of the Umayyad Caliph Hisham ibn Abd al-Malik (r. 723–743), who distinguished himself in the Arab–Byzantine
Wars. His son, Abd al-Rahman ibn Mu'awiya, was the founder of the Emirate of Córdoba and the Umayyad line of al-Andalus.
</item 9>

<item 10>
Umayyad Caliphate
Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the
Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the
revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong
positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among
the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his
lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence
of alcohol.
</item 10>
=== END ITEM id=870cbe25a2b80d8c ===

=== ITEM id=50cb45f341823414 ===
Gold sentences and facts:
Sentence 0: Liberia has a long, rich history in textile arts and quilting, as the settlers brought with them their sewing and quilting skills. Liberia hosted National Fairs in 1857 and 1858 in which prizes were awarded for various needle arts. One of the most well-known Liberian quilters was Martha Ann Ricks, who presented a quilt featuring the famed Liberian coffee tree to Queen Victoria in 1892. When President Ellen Johnson Sirleaf moved into the Executive Mansion, she reportedly had a Liberian-made quilt installed in her presidential office.
  Fact 0.0: Liberia has a long, rich history in textile arts and quilting.
  Fact 0.1: The settlers brought their sewing and quilting skills with them to Liberia.
  Fact 0.2: Liberia hosted National Fairs in 1857 and 1858.
  Fact 0.3: Prizes were awarded for various needle arts at the National Fairs.
  Fact 0.4: Martha Ann Ricks was one of the most well-known Liberian quilters.
  Fact 0.5: Martha Ann Ricks presented a quilt featuring the famed Liberian coffee tree to Queen Victoria in 1892.
  Fact 0.6: President Ellen Johnson Sirleaf reportedly had a Liberian-made quilt installed in her presidential office when she moved into the Executive Mansion.
Sentence 1: Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in mourning black, while Buckingham Palace remained shuttered for most of the year.
  Fact 1.0: Widowed in 1861, the Queen withdrew from public life.
  Fact 1.1: The grief-stricken Queen left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House.
  Fact 1.2: For many years the palace was seldom used, even neglected.
  Fact 1.3: In 1864, a note was found pinned to the fence of Buckingham Palace.
  Fact 1.4: The note said: 'These commanding premises to be let or sold, in consequence of the late occupant's declining business.'
  Fact 1.5: Eventually, public opinion forced the Queen to return to London.
  Fact 1.6: Even after returning, the Queen preferred to live elsewhere whenever possible.
  Fact 1.7: Court functions were still held at Windsor Castle.
  Fact 1.8: Court functions were presided over by the sombre Queen, who habitually dressed in mourning black.
  Fact 1.9: Buckingham Palace remained shuttered for most of the year.

Retrieved items:
<item 1>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 1>

<item 2>
Treebeard
The Ents at the Entmoot decline Merry and Pippin's request for help. Treebeard is carrying the Hobbits through Fangorn Forest when Pippin gets an idea: he asks
Treebeard to carry them toward Isengard, because that is the ``last place ''Saruman would look for them. When Treebeard gets close to the forest's edge, he sees
the devastation wrought by Saruman's Orcs. The trees have all been hacked down to serve as fuel for Saruman's war machines. In anger, Treebeard summons the
other Ents, who emerge from the forest. They attack Isengard and flood it. Treebeard, in addition, sends the Huorns to attack Saruman's Orcs as they retreated
from Helm's Deep. In a deleted scene, Treebeard mentions to the hobbits about the Entwives and how they literally were lost. He also rescues them from a tree
that holds them captive (similar to a scene in the novel of The Fellowship of the Ring, with Tom Bombadil).
</item 2>

<item 3>
Buckingham
Buckingham and the surrounding area has been settled for some time with evidence of Roman settlement found in several sites close the River Great Ouse,
including a temple south of the A421 at Bourton Grounds which was excavated in the 1960s and dated to the 3rd century AD. A possible Roman building was
identified at Castle Fields in the 19th century. Pottery, kiln furniture and areas of burning found at Buckingham industrial estate suggest the site of some
early Roman pottery kilns here.
</item 3>

<item 4>
William Banting
In the early 19th century, the family business of William Banting of St. James’s Street, London, was among the most eminent companies of funeral directors in
Britain. As funeral directors to the Royal Household itself, the Banting family conducted the funerals of King George III in 1820, King George IV in 1830, the
Duke of Gloucester in 1834, the Duke of Wellington in 1852, Prince Albert in 1861, Prince Leopold in 1884, Queen Victoria in 1901, and King Edward VII in 1910.
The royal undertaking warrant for the Banting family eventually ended in 1928 with the retirement of William Westport Banting.
</item 4>

<item 5>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 5>

<item 6>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 6>

<item 7>
Christmas tree
Although the tradition of decorating the home with evergreens was long established, the custom of decorating an entire small tree was unknown in Britain until
some two centuries ago. At the time of the personal union with Hanover, George III's German - born wife, Charlotte of Mecklenburg - Strelitz, introduced a
Christmas tree at a party she gave for children in 1800. The custom did not at first spread much beyond the royal family. Queen Victoria as a child was familiar
with it and a tree was placed in her room every Christmas. In her journal for Christmas Eve 1832, the delighted 13 - year - old princess wrote:
</item 7>

<item 8>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 8>

<item 9>
List of monarchs in Britain by length of reign
Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria.
On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
</item 9>

<item 10>
Princess Louise Margaret of Prussia
Princess Louise Margaret of Prussia (Louise Margaret Alexandra Victoria Agnes; later Duchess of Connaught and Strathearn; 25 July 1860 – 14 March 1917) was a
German princess, and later a member of the British Royal Family, the wife of Prince Arthur, Duke of Connaught and Strathearn. She also served as the Viceregal
Consort of Canada, when her husband served as the Governor General of Canada from 1911 to 1916. King Carl XVI Gustaf of Sweden and Queens Margrethe II of
Denmark and Anne-Marie of Greece are among her great-grandchildren.
</item 10>

<item 11>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 11>

<item 12>
Olivia Mariamne Devenish
Olivia Mariamne Devenish (16 February 1771 – 26 November 1814), was the spouse of Thomas Stamford Raffles, vice governor of Java (1811–1816), from 1805 to 1814.
A memorial monument was erected to her memory in the botanical garden of Buitenzorg (Bogor).
</item 12>

<item 13>
Hobcaw Barony
Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw
Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch
between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936.
By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research
preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th
century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
</item 13>

<item 14>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 14>

<item 15>
Shirley Plantation
Shirley Plantation is an estate located on the north bank of the James River in Charles City County, Virginia, USA. It is located on State Route 5, a scenic
byway which runs between the independent cities of Richmond and Williamsburg. Shirley Plantation is the oldest active plantation in Virginia and is the oldest
family-owned business in North America, dating back to 1614 with operations starting in 1638. The plantation was added to the National Register in 1969 and
declared a National Historic Landmark in 1970.
</item 15>

<item 16>
Bermuda
Because of its limited land area, Bermuda has had difficulty with over-population. In the first two centuries of settlement, it relied on steady human
emigration to keep the population manageable.[citation needed] Before the American Revolution more than ten thousand Bermudians (over half of the total
population through the years) gradually emigrated, primarily to the Southern United States. As Great Britain displaced Spain as the dominant European imperial
power, it opened up more land for colonial development. A steady trickle of outward migration continued. With seafaring the only real industry in the early
decades, by the end of the 18th century, at least a third of the island's manpower was at sea at any one time.
</item 16>

<item 17>
Buckingham Chantry Chapel
Buckingham Chantry Chapel (also known as the Old Latin School) is a 15th-century chapel and a National Trust property in Buckingham, Buckinghamshire, England.
The chapel is the oldest building in Buckingham and is noted in particular for its Norman doorway. Few buildings in Buckingham date to before the 18th century,
as a large fire destroyed much of the town in 1725. The chapel is a Grade II* listed building, being added to the list by English Heritage on 13 October 1952.
</item 17>

<item 18>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 18>

<item 19>
Queen Victoria
Victoria's self-imposed isolation from the public diminished the popularity of the monarchy, and encouraged the growth of the republican movement. She did
undertake her official government duties, yet chose to remain secluded in her royal residences—Windsor Castle, Osborne House, and the private estate in Scotland
that she and Albert had acquired in 1847, Balmoral Castle. In March 1864, a protester stuck a notice on the railings of Buckingham Palace that announced "these
commanding premises to be let or sold in consequence of the late occupant's declining business". Her uncle Leopold wrote to her advising her to appear in
public. She agreed to visit the gardens of the Royal Horticultural Society at Kensington and take a drive through London in an open carriage.
</item 19>

<item 20>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 20>

<item 21>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 21>

<item 22>
Lady Arbella Stuart
Lady Arbella Stuart (1575 – 25 September 1615) (or Arabella, or Stewart) was an English noblewoman who was considered a possible successor to Queen Elizabeth I
of England.
</item 22>

<item 23>
Cammie King
Eleanore Cammack ``Cammie ''King (August 5, 1934 -- September 1, 2010) was an American child actress. She is best known for her portrayal of`` Bonnie Blue
Butler'' in Gone with the Wind (1939). She also provided the voice for the doe ``Faline ''as a fawn in the animated Disney film, Bambi (1942).
</item 23>

<item 24>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 24>

<item 25>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 25>

<item 26>
Mary, Princess Royal and Countess of Harewood
Mary, Princess Royal and Countess of Harewood (Victoria Alexandra Alice Mary; 25 April 1897 – 28 March 1965) was a member of the British royal family. She was
the third child and only daughter of King George V and Queen Mary and was born during the reign of Queen Victoria, her great-grandmother. Mary was the paternal
aunt of the current British monarch, Queen Elizabeth II. Her education started at home. World War I brought Mary out of seclusion as she launched a charity
campaign to support British troops and sailors. She eventually became a nurse. Mary married Viscount Lascelles (later the Earl of Harewood) in 1922. She was an
avid collector of jewellery.
</item 26>

<item 27>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 27>

<item 28>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 28>

<item 29>
Elizabeth II
Elizabeth's only sibling, Princess Margaret, was born in 1930. The two princesses were educated at home under the supervision of their mother and their
governess, Marion Crawford. Lessons concentrated on history, language, literature and music. Crawford published a biography of Elizabeth and Margaret's
childhood years entitled The Little Princesses in 1950, much to the dismay of the royal family. The book describes Elizabeth's love of horses and dogs, her
orderliness, and her attitude of responsibility. Others echoed such observations: Winston Churchill described Elizabeth when she was two as "a character. She
has an air of authority and reflectiveness astonishing in an infant." Her cousin Margaret Rhodes described her as "a jolly little girl, but fundamentally
sensible and well-behaved".
</item 29>

<item 30>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 30>

<item 31>
Elizabeth II
Elizabeth's many historic visits and meetings include a state visit to the Republic of Ireland and reciprocal visits to and from the Pope. She has seen major
constitutional changes, such as devolution in the United Kingdom, Canadian patriation, and the decolonisation of Africa. She has also reigned through various
wars and conflicts involving many of her realms. She is the world's oldest reigning monarch as well as Britain's longest-lived. In 2015, she surpassed the reign
of her great-great-grandmother, Queen Victoria, to become the longest-reigning British head of state and the longest-reigning queen regnant in world history.
</item 31>

<item 32>
Queen Victoria
Victoria married her first cousin, Prince Albert of Saxe-Coburg and Gotha, in 1840. Their nine children married into royal and noble families across the
continent, tying them together and earning her the sobriquet "the grandmother of Europe". After Albert's death in 1861, Victoria plunged into deep mourning and
avoided public appearances. As a result of her seclusion, republicanism temporarily gained strength, but in the latter half of her reign her popularity
recovered. Her Golden and Diamond Jubilees were times of public celebration.
</item 32>

<item 33>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 33>

<item 34>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 34>

<item 35>
Queen Victoria
At the start of her reign Victoria was popular, but her reputation suffered in an 1839 court intrigue when one of her mother's ladies-in-waiting, Lady Flora
Hastings, developed an abdominal growth that was widely rumoured to be an out-of-wedlock pregnancy by Sir John Conroy. Victoria believed the rumours. She hated
Conroy, and despised "that odious Lady Flora", because she had conspired with Conroy and the Duchess of Kent in the Kensington System. At first, Lady Flora
refused to submit to a naked medical examination, until in mid-February she eventually agreed, and was found to be a virgin. Conroy, the Hastings family and the
opposition Tories organised a press campaign implicating the Queen in the spreading of false rumours about Lady Flora. When Lady Flora died in July, the
post-mortem revealed a large tumour on her liver that had distended her abdomen. At public appearances, Victoria was hissed and jeered as "Mrs. Melbourne".
</item 35>

<item 36>
Wedding dress of Princess Elizabeth
The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in
Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman
Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain,
lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
</item 36>

<item 37>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 37>

<item 38>
Buckingham Palace
Buckingham Palace (UK: ) is the London residence and administrative headquarters of the monarch of the United Kingdom. Located in the City of Westminster, the
palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times of national rejoicing and
mourning.
</item 38>

<item 39>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 39>

<item 40>
Buckingham Palace
When paying a state visit to Britain, foreign heads of state are usually entertained by the Queen at Buckingham Palace. They are allocated a large suite of
rooms known as the Belgian Suite, situated at the foot of the Minister's Staircase, on the ground floor of the north-facing Garden Wing. The rooms of the suite
are linked by narrow corridors, one of them is given extra height and perspective by saucer domes designed by Nash in the style of Soane. A second corridor in
the suite has Gothic influenced cross over vaulting. The Belgian Rooms themselves were decorated in their present style and named after Prince Albert's uncle
Léopold I, first King of the Belgians. In 1936, the suite briefly became the private apartments of the palace when they were occupied by King Edward VIII.
</item 40>

<item 41>
Buckingham Palace
Buckingham Palace (UK: / ˈbʌkɪŋəm ˈpælɪs /) is the London residence and administrative headquarters of the reigning monarch of the United Kingdom. Located in
the City of Westminster, the palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times
of national rejoicing and mourning.
</item 41>

<item 42>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 42>

<item 43>
University of Buckingham
The University of Buckingham (UB) is a non-profit, private university in the UK and the oldest of the country's five private universities. It is located in
Buckingham, England, and was founded as the University College at Buckingham (UCB) in 1973, admitting its first students in 1976. It was granted university
status by royal charter in 1983. Buckingham offers bachelor's degrees, master's degrees and doctoral degrees through five "schools" (or faculties) of study.
</item 43>

<item 44>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 44>

<item 45>
Raid on Richmond
Prior to the beginning of the raid, Thomas Jefferson, the then - Governor of Virginia, had moved the capital of Virginia from Williamsburg to Richmond, because
of its strategically central, defensible location. In the event of an attack, Jefferson moved all of the town's military supplies to a foundry five miles
outside of Richmond. Little did Jefferson know how big of an attack would soon follow.
</item 45>

<item 46>
Liberia
Liberia has a long, rich history in textile arts and quilting, as the settlers brought with them their sewing and quilting skills. Liberia hosted National Fairs
in 1857 and 1858 in which prizes were awarded for various needle arts. One of the most well-known Liberian quilters was Martha Ann Ricks, who presented a quilt
featuring the famed Liberian coffee tree to Queen Victoria in 1892. When President Ellen Johnson Sirleaf moved into the Executive Mansion, she reportedly had a
Liberian-made quilt installed in her presidential office.
</item 46>

<item 47>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 47>

<item 48>
History of coffee
The origin and history of coffee dates back to the 10th century, and possibly earlier with a number of reports and legends surrounding its first use. The native
(undomesticated) origin of coffee is thought to have been Ethiopia. The earliest substantiated evidence of either coffee drinking or knowledge of the coffee
tree is from the 15th century, in the Sufi monasteries of Yemen. By the 16th century, it had reached the rest of the Middle East, South India (Coorg), Persia,
Turkey, Horn of Africa, and northern Africa. Coffee then spread to the Balkans, Italy and to the rest of Europe, to South East Asia and then to America.
</item 48>

<item 49>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 49>

<item 50>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 50>
=== END ITEM id=50cb45f341823414 ===

=== ITEM id=e98292e5f3d63335 ===
Gold sentences and facts:
Sentence 0: Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler, 7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
  Fact 0.0: Alice Clere died in 1538
  Fact 0.1: Alice Clere was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler)
  Fact 0.2: Margaret Ormond was the daughter and co-heiress of Thomas Butler, 7th Earl of Ormond
  Fact 0.3: Alice Clere was the sister of Thomas Boleyn, 1st Earl of Wiltshire
  Fact 0.4: Alice Clere was the aunt of King Henry VIII's second Queen, Anne Boleyn
Sentence 1: Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
  Fact 1.0: Sir William Boleyn lived from 1451 to 10 October 1505
  Fact 1.1: Sir William Boleyn was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London
  Fact 1.2: Sir William Boleyn's wife was Anne Hoo
  Fact 1.3: Sir William Boleyn was the father of Thomas Boleyn, 1st Earl of Wiltshire
  Fact 1.4: Sir William Boleyn was the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn

Retrieved items:
<item 1>
Prince Albert Victor, Duke of Clarence and Avondale
Prince Albert Victor, Duke of Clarence and Avondale (Albert Victor Christian Edward; 8 January 1864 – 14 January 1892), was the eldest child of the Prince and
Princess of Wales (later King Edward VII and Queen Alexandra) and grandson of the reigning British monarch, Queen Victoria. From the time of his birth, he was
second in the line of succession to the British throne, but never became king because he died before his father and grandmother.
</item 1>

<item 2>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 2>

<item 3>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 3>

<item 4>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 4>

<item 5>
My Father's Eyes (song)
The song is inspired by the fact that Clapton never met his father, who died in 1985. Describing how Clapton wishes he knew his father, ``My Father's Eyes
''also refers to Clapton's son Conor, who died at age four after falling from an apartment window.`` In it I tried to describe the parallel between looking in
the eyes of my son, and the eyes of the father that I never met, through the chain of our blood'', said Clapton in his autobiography.
</item 5>

<item 6>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 6>

<item 7>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 7>

<item 8>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 8>

<item 9>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 9>

<item 10>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 10>
=== END ITEM id=e98292e5f3d63335 ===
