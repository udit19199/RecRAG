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

=== ITEM id=05c51e6adaa62004 ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017 (2017 - 01 - 20) TBA
  Fact 0.0: Season 1 had 20 episodes, originally aired from February 21, 2003 (first aired) to September 26, 2003 (last aired).
  Fact 0.1: Season 2 had 23 episodes, originally aired from January 16, 2004 to November 5, 2004.
  Fact 0.2: Season 3 had 23 episodes, originally aired from February 18, 2005 to November 4, 2005.
  Fact 0.3: Season 4 had 24 episodes, originally aired from February 17, 2006 to November 17, 2006.
  Fact 0.4: Season 5 had 24 episodes, originally aired from February 16, 2007 to November 2, 2007.
  Fact 0.5: Season 6 had 27 episodes, originally aired from January 11, 2008 to November 14, 2008.
  Fact 0.6: Season 7 had 31 episodes, originally aired from February 20, 2009 to October 16, 2009.
  Fact 0.7: Season 8 had 25 episodes, originally aired from February 19, 2010 to November 12, 2010.
  Fact 0.8: Season 9 had 35 episodes, originally aired from January 14, 2011 to November 11, 2011.
  Fact 0.9: Season 10 had 35 episodes, originally aired from January 13, 2012 to November 16, 2012.
  Fact 0.10: Season 11 had 35 episodes, originally aired from January 18, 2013 to November 22, 2013.
  Fact 0.11: Season 12 had 35 episodes, originally aired from January 17, 2014 to November 21, 2014.
  Fact 0.12: Season 13 had 35 episodes, originally aired from January 9, 2015 to November 20, 2015.
  Fact 0.13: Season 14 had 38 episodes, originally aired from January 15, 2016 to November 11, 2016.
  Fact 0.14: Season 15 has an episode count of TBA and a first aired date of January 20, 2017.
  Fact 0.15: Season 15 has a last aired date of TBA.
Sentence 1: Politically Incorrect was an American late-night, half-hour political talk show hosted by Bill Maher that aired from 1993 to 2002. It premiered on Comedy Central in 1993, moved to ABC in January 1997, and was canceled in 2002.
  Fact 1.0: Politically Incorrect was an American late-night, half-hour political talk show.
  Fact 1.1: Politically Incorrect was hosted by Bill Maher.
  Fact 1.2: Politically Incorrect aired from 1993 to 2002.
  Fact 1.3: Politically Incorrect premiered on Comedy Central in 1993.
  Fact 1.4: Politically Incorrect moved to ABC in January 1997.
  Fact 1.5: Politically Incorrect was canceled in 2002.

Retrieved items:
<item 1>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 1>

<item 2>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 2>

<item 3>
Die Hippie, Die
"Die Hippie, Die" is the second episode in the ninth season of the American animated television series "South Park". The 127th episode overall, it originally
aired on Comedy Central in the United States on March 16, 2005. In the episode, Cartman works to rid South Park from an infestation of hippies. The episode
parodies the 2003 film "The Core".
</item 3>

<item 4>
The New New Rules
The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was
published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
</item 4>

<item 5>
Insecurity (South Park)
"Insecurity" is the tenth episode of the sixteenth season of the American animated sitcom "South Park", and the 233rd episode of the series overall. It aired on
Comedy Central in the United States on October 10, 2012.
</item 5>

<item 6>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 6>

<item 7>
Politically Incorrect
Politically Incorrect was an American late-night, half-hour political talk show hosted by Bill Maher that aired from 1993 to 2002. It premiered on Comedy
Central in 1993, moved to ABC in January 1997, and was canceled in 2002.
</item 7>

<item 8>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 8>

<item 9>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 9>

<item 10>
Alive and Schticking
"Alive and Schticking" is the season premiere of the American television series "Will & Grace"s eighth season. It was written by Bill Wrubel and directed by
series producer James Burrows. The episode was broadcast live on NBC in the United States on September 29, 2005, and was performed twice by the actors that
evening for the East and West coasts. Alec Baldwin guest starred in "Alive and Schticking" and received an Emmy Award nomination for his performance.
</item 10>

<item 11>
The Funny Side
The Funny Side is an American sketch comedy program that aired on NBC as part of its 1971 fall lineup.
</item 11>

<item 12>
Better Call Saul (season 4)
The first and second seasons mainly took place in 2002, with season three advancing the storyline to 2003. The fourth season also takes place mainly in 2003,
with the last three episodes taking place in 2004. In season four, Jimmy (Bob Odenkirk) and Kim (Rhea Seehorn) struggle to cope with Chuck's (Michael McKean)
death. Howard Hamlin (Patrick Fabian) believes that his decision to force Chuck out of HHM led to Chuck's death, and suffers with depression and disengagement
from work. Mike (Jonathan Banks) performs security inspections at Madrigal, disregarding the fact that his consulting contract was supposed to be only a paper
transaction. Gus (Giancarlo Esposito) has his suspicions about Nacho (Michael Mando) after Hector's (Mark Margolis) stroke. Nacho becomes a mole for Gus inside
the Salamanca organization. Gus hires an engineer and construction crew to begin construction of the meth ``superlab ''under the industrial laundry. Lalo
Salamanca (Tony Dalton) arrives to begin running the family's drug business.
</item 12>

<item 13>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 13>

<item 14>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 14>

<item 15>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 15>

<item 16>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 16>

<item 17>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 17>

<item 18>
Cheaters
As of October 2016, Cheaters has started its seventeenth season. On June 2 2018 longtime Cheaters detective Detective Gomez posted on his YouTube page that they
will be filming new episodes of Cheaters and will begin to show new episodes in September 2018 after a long hiatus.
</item 18>
=== END ITEM id=05c51e6adaa62004 ===

=== ITEM id=99a3633ec8957024 ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 0.1: The four former regions were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.3: Ibn Saud united the four regions into a single state.
  Fact 0.4: Ibn Saud united the regions through a series of conquests beginning in 1902.
  Fact 0.5: The conquests began in 1902 with the capture of Riyadh.
  Fact 0.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.7: Saudi Arabia has since been an absolute monarchy.
  Fact 0.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called "the predominant feature of Saudi culture".
  Fact 0.10: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.11: Saudi Arabia is sometimes called "the Land of the Two Holy Mosques".
  Fact 0.12: That name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.13: Mecca and Medina are the two holiest places in Islam.
  Fact 0.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.15: As of 2013, 20 million people in Saudi Arabia were Saudi nationals.
  Fact 0.16: As of 2013, 8 million people in Saudi Arabia were foreigners.
  Fact 0.17: As of 2017, the population of Saudi Arabia is 33 million.
  Fact 0.18: The state's official language is Arabic.
Sentence 1: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict between the Persian Gulf neighbors.
  Fact 1.0: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer.
  Fact 1.1: The ceasefire ended the eight-year conflict between the Persian Gulf neighbors.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 2.3: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.5: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 2.6: The exact size of Saudi Arabia remains unknown because of the undefined boundaries.
  Fact 2.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.9: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.10: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 3.0: The term "Near East" has been disgraced in diplomatic and military circles.
  Fact 3.1: "Middle East" prevailed over "Near East" in diplomatic and military circles.
  Fact 3.2: "Near East" continues in some circles at the discretion of the defining agency or academic department.
  Fact 3.3: The Near East and Middle East are not generally considered distinct regions as they were at their original definition.

Retrieved items:
<item 1>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 1>

<item 2>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 2>

<item 3>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 3>

<item 4>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 4>

<item 5>
Near East
The U.S. Agency for International Development (USAID), an independent agency under the Department of State established in place of the Marshall Plan for the
purpose of determining and distributing foreign aid, does not use the term Near East. Its definition of Middle East corresponds to that of the State Department,
which officially prefers the term Near East.
</item 5>

<item 6>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 6>

<item 7>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 7>

<item 8>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 8>

<item 9>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 9>

<item 10>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 10>
=== END ITEM id=99a3633ec8957024 ===

=== ITEM id=89309f606c539d59 ===
Gold sentences and facts:
Sentence 0: Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me, Myself and I" and "Naughty Girl", both reached the top-five. The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for "Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The Closer I Get to You" with Luther Vandross.
  Fact 0.0: Beyoncé's first solo recording was a feature on Jay Z's '03 Bonnie & Clyde.
  Fact 0.1: That feature was released in October 2002.
  Fact 0.2: That feature peaked at number four on the U.S. Billboard Hot 100 chart.
  Fact 0.3: Beyoncé's first solo album, Dangerously in Love, was released on June 24, 2003.
  Fact 0.4: Dangerously in Love was released after Michelle Williams and Kelly Rowland had released their solo efforts.
  Fact 0.5: Dangerously in Love sold 317,000 copies in its first week.
  Fact 0.6: Dangerously in Love debuted atop the Billboard 200.
  Fact 0.7: Dangerously in Love has since sold 11 million copies worldwide.
  Fact 0.8: The album's lead single, 'Crazy in Love', featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US.
  Fact 0.9: The single 'Baby Boy' also reached number one.
  Fact 0.10: The singles 'Me, Myself and I' and 'Naughty Girl' both reached the top five.
  Fact 0.11: The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards.
  Fact 0.12: The five awards were Best Contemporary R&B Album.
  Fact 0.13: The five awards included Best Female R&B Vocal Performance for 'Dangerously in Love 2'.
  Fact 0.14: The five awards included Best R&B Song and Best Rap/Sung Collaboration for 'Crazy in Love'.
  Fact 0.15: The five awards included Best R&B Performance by a Duo or Group with Vocals for 'The Closer I Get to You' with Luther Vandross.
Sentence 1: In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his different experiences all together in different verses.
  Fact 1.0: In an interview with Bill Maher, Jay-Z stated that this song was inspired by three different relationships he had in the past.
  Fact 1.1: Jay-Z stated that he wrote about his different experiences all together in different verses.

Retrieved items:
<item 1>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 1>

<item 2>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 2>

<item 3>
Destiny's Child
Destiny's Child was an American girl group whose final and best - known line - up comprised Beyoncé Knowles, Kelly Rowland, and Michelle Williams. Formed in
1997 in Houston, Texas, Destiny's Child members began their musical career as Girl's Tyme, formed in 1990, comprising Knowles, Rowland, LaTavia Roberson, and
LeToya Luckett among others. After years of limited success, the quartet were signed in 1997 to Columbia Records and Music World Entertainment as Destiny's
Child. Destiny's Child was launched into mainstream recognition following the release of their best - selling second album, The Writing's on the Wall (1999),
which contained the number - one singles ``Bills, Bills, Bills ''and`` Say My Name''. Despite critical and commercial success, the group was plagued by internal
conflict and legal turmoil, as Roberson and Luckett attempted to split from the group's manager Mathew Knowles, citing favoritism of Knowles and Rowland.
</item 3>

<item 4>
That Wasn't Me
"That Wasn't Me" is a song by American recording artist Brandi Carlile. The song serves as the lead single off Carlile's fourth studio album, "Bear Creek".
</item 4>

<item 5>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 5>

<item 6>
Beyoncé
Beyoncé's first solo recording was a feature on Jay - Z's ``'03 Bonnie & Clyde ''that was released in October 2002, peaking at number four on the U.S. Billboard
Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo
efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead
single,`` Crazy in Love'', featuring Jay - Z, became Beyoncé's first number - one single as a solo artist in the US. The single ``Baby Boy ''also reached number
one, and singles,`` Me, Myself and I'' and ``Naughty Girl '', both reached the top - five.
</item 6>

<item 7>
The Broadway Album
The Broadway Album is the twenty-fourth studio album by director, composer, actress and singer Barbra Streisand, released by Columbia Records on November 5,
1985. Consisting mainly of classic show tunes, the album marked a major shift in Streisand's career. She had spent ten years appearing in musicals and singing
standards on her albums in the 1960s. Beginning with the album "Stoney End" in 1971 and ending with the album "Emotion" in 1984, Streisand sang mostly rock,
pop, folk, and disco-oriented songs for Columbia records. Noted Broadway composer Stephen Sondheim personally penned additional lyrics for the songs "Putting It
Together" and "Send in the Clowns" on request of the singer. The album, originally released on the Columbia label and subsequently re-released by Columbia and
Sony Records, was a critical and commercial success. First certified gold by the RIAA on January 13, 1986, it reached four times platinum on January 31, 1995.
</item 7>

<item 8>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 8>

<item 9>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles "It's My Party" and its follow-up, "Judy's Turn to Cry". The album
was rushed out after "It's My Party" became a big hit, and the songs are mostly about crying, linking to the hit single's first line "It's my party and I'll cry
if I want to", incorporating songs with titles such as "Cry", "Just Let Me Cry" and "Cry and You Cry Alone". Besides the hit singles, the album included pop
standards such as "Misty", "Cry Me a River" and "What Kind of Fool Am I?". The album reached #24 on the "Billboard" 200. Edsel Records released the album on
Compact Disc in 2000 in combination with Gore's second album, "Lesley Gore Sings of Mixed-Up Hearts". The album was named the 181st best album of the 1960s by
"Pitchfork".
</item 9>

<item 10>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 10>

<item 11>
Darlings (Kevin Drew album)
Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
</item 11>

<item 12>
Talk to Me (Anita Baker song)
"Talk to Me" is a 1990 song by American recording artist Anita Baker. The song was released as the lead single in support of her "platinum" selling album,
"Compositions". "Talk to Me" became a top five R&B hit, peaking at number three on "Billboard's" Hot Black Singles and number four on Adult Contemporary Songs.
</item 12>

<item 13>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 13>

<item 14>
Suga Mama
The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina
Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for
the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of
the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and
riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles
rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had
never previously been on mechanical bull.
</item 14>

<item 15>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 15>

<item 16>
We Got Hood Love
"We Got Hood Love" (or simply "Hood Love") is a song performed by American R&B recording artist Mary J. Blige and features American singer Trey Songz. It was
released as the third American (fourth overall) and last single from her ninth studio album, "Stronger with Each Tear". The song was originally sung with Blige
& Johnta Austin.
</item 16>

<item 17>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 17>

<item 18>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 18>

<item 19>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 19>

<item 20>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 20>

<item 21>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 21>

<item 22>
Closer (Josh Groban album)
Closer is the second studio album by vocalist Josh Groban, released in November 2003. Much like his first studio album, half of this album's songs are sung in
English, with the remainder sung in various other languages (Italian, Spanish and French). "Closer" was the top selling classical album of the 2000s in the US,
according to Nielsen SoundScan.
</item 22>

<item 23>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 23>

<item 24>
Empire State of Mind
The song originally featured Hunte on the hook, but when Hunte and Sewell-Ulepic were asked if they thought anyone else would be more appropriate for the
chorus, Hunte suggested Keys. Mary J. Blige was also considered for the part, but Keys was chosen after Jay-Z heard the song's piano loop. "Empire State of
Mind" contains songwriting contributions from Keys and Shux. The song was described by critics as an "orchestral rap ballad" with "crashing piano chords" and a
"soaring" hook. It contains references to various locations in New York and its famous residents, while describing the city's essence. Profanity is present
throughout the song and, although it is usually included during live performances, it was omitted during the performance at Game 2 of the 2009 World Series.
</item 24>

<item 25>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 25>

<item 26>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 26>

<item 27>
Crying in the Rain
"Crying in the Rain" is a song written by Howard Greenfield and Carole King and originally recorded by The Everly Brothers. The single peaked at #6 on the U.S.
pop charts in 1962.
</item 27>

<item 28>
Beyoncé
The feminism and female empowerment themes on Beyoncé's second solo album B'Day were inspired by her role in Dreamgirls and by singer Josephine Baker. Beyoncé
paid homage to Baker by performing "Déjà Vu" at the 2006 Fashion Rocks concert wearing Baker's trademark mini-hula skirt embellished with fake bananas.
Beyoncé's third solo album I Am... Sasha Fierce was inspired by Jay Z and especially by Etta James, whose "boldness" inspired Beyoncé to explore other musical
genres and styles. Her fourth solo album, 4, was inspired by Fela Kuti, 1990s R&B, Earth, Wind & Fire, DeBarge, Lionel Richie, Teena Marie with additional
influences by The Jackson 5, New Edition, Adele, Florence and the Machine, and Prince.
</item 28>

<item 29>
Beyoncé
Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot
100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts.
The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy
in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me,
Myself and I" and "Naughty Girl", both reached the top-five.
</item 29>

<item 30>
Beyoncé
Beyoncé has received numerous awards. As a solo artist she has sold over 15 million albums in the US, and over 118 million records worldwide (a further 60
million additionally with Destiny's Child), making her one of the best-selling music artists of all time. The Recording Industry Association of America (RIAA)
listed Beyoncé as the top certified artist of the 2000s, with a total of 64 certifications. Her songs "Crazy in Love", "Single Ladies (Put a Ring on It)",
"Halo", and "Irreplaceable" are some of the best-selling singles of all time worldwide. In 2009, The Observer named her the Artist of the Decade and Billboard
named her the Top Female Artist and Top Radio Songs Artist of the Decade. In 2010, Billboard named her in their "Top 50 R&B/Hip-Hop Artists of the Past 25
Years" list at number 15. In 2012 VH1 ranked her third on their list of the "100 Greatest Women in Music". Beyoncé was the first female artist to be honored
with the International Artist Award at the American Music Awards.
</item 30>

<item 31>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles ``It's My Party ''and its follow - up,`` Judy's Turn to Cry''. The
album was rushed out after ``It's My Party ''became a big hit, and the songs are mostly about crying, linking to the hit single's first line`` It's my party and
I'll cry if I want to'', incorporating songs with titles such as ``Cry '',`` Just Let Me Cry'' and ``Cry and You Cry Alone ''. Besides the hit singles, the
album included pop standards such as`` Misty'', ``Cry Me a River ''and`` What Kind of Fool Am I?''. The album reached # 24 on the Billboard 200. Edsel Records
released the album on Compact Disc in 2000 in combination with Gore's second album, Lesley Gore Sings of Mixed - Up Hearts. The album was named the 181st best
album of the 1960s by Pitchfork.
</item 31>

<item 32>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 32>

<item 33>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 33>

<item 34>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 34>

<item 35>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 35>

<item 36>
Mama's Broken Heart
"Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert. It was released on January 14, 2013 as the fourth single from
Lambert's album, "Four the Record" (2011). "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves, and is about a woman losing
control after a break-up and ignoring her mother's advice on dealing with such a situation.
</item 36>

<item 37>
Beyoncé
Beyoncé's music is generally R&B, but she also incorporates pop, soul and funk into her songs. 4 demonstrated Beyoncé's exploration of 90s-style R&B, as well as
further use of soul and hip hop than compared to previous releases. While she almost exclusively releases English songs, Beyoncé recorded several Spanish songs
for Irreemplazable (re-recordings of songs from B'Day for a Spanish-language audience), and the re-release of B'Day. To record these, Beyoncé was coached
phonetically by American record producer Rudy Perez.
</item 37>

<item 38>
Back to Black
Back to Black is the second and final studio album by English singer and songwriter Amy Winehouse, released on 27 October 2006 by Island Records. Winehouse
predominantly based the album on her tumultuous relationship with then-ex-boyfriend and future husband Blake Fielder-Civil, who temporarily left her to pursue
his previous ex-girlfriend. Their short-lived separation spurred her to create an album that explores the themes of guilt, grief, infidelity and heartbreak in a
relationship.
</item 38>

<item 39>
Body Talk Pt. 2
Body Talk Pt. 2 is the sixth studio album by Swedish recording artist Robyn. It was released on 6 September 2010, by Konichiwa Records. The album is the second
part of the "Body Talk" trilogy, which consists of three mini-albums, all released during 2010. Robyn started working on songs for the album when "Body Talk Pt.
1" (2010) was still in development, and she collaborated with Klas Åhlund, Kleerup, Savage Skulls, Diplo, Snoop Dogg and Niggaracci. Musically, the songs on
"Body Talk Pt. 2" are upbeat and a mixture between electro, house, hip hop and disco.
</item 39>

<item 40>
Madonna (entertainer)
In 2012, Madonna performed at Super Bowl XLVI halftime show, visualized by Cirque Du Soleil and Jamie King and featured special guests LMFAO, Nicki Minaj,
M.I.A. and Cee Lo Green. It became the then most-watched Super Bowl halftime show in history with 114 million viewers, higher than the game itself. It was also
revealed that the singer had signed a three-album deal with Interscope Records, who would act as the distributor in partnership with her 360 deal with Live
Nation. Her twelfth studio album, MDNA, was released in March 2012 and saw collaboration with various producers, most notably with William Orbit again and
Martin Solveig. The album was well received by music critics, with Priya Elan from NME calling it "a ridiculously enjoyable romp", citing its "psychotic,
soul-bearing stuff" as "some of the most visceral stuff she's ever done." MDNA debuted at number one on the Billboard 200 and many other countries worldwide.
Madonna surpassed Elvis Presley's record for the most number-one album by a solo artist in the UK.
</item 40>

<item 41>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 41>

<item 42>
Ring the Alarm
"Ring the Alarm" is a song recorded by American singer Beyoncé for her second studio album, "B'Day" (2006). It was written by Knowles, Kasseem "Swizz Beatz"
Dean and Sean Garrett. Columbia Records released "Ring the Alarm" as the second single from "B'Day" in the United States on October 17, 2006, while
"Irreplaceable" (2006) was serviced as the album's second international and third US single. The song's development was motivated by Knowles' role in the
Broadway musical adaptation "Dreamgirls" (2006). The cover art of "Ring the Alarm" proved controversial because Knowles used alligators during the photography
session. PETA declared that Knowles' posing with a baby alligator was arguably abusive to an animal.
</item 42>

<item 43>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 43>

<item 44>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 44>

<item 45>
I Guess I'll Have to Cry, Cry, Cry
"I Guess I'll Have to Cry, Cry, Cry" is a song written and performed by James Brown. Released as a single in 1968, it charted #15 R&B and #55 Pop. The Wailers
recorded a reggae version of the song under the title "My Cup" on their 1970 album "Soul Rebels".
</item 45>

<item 46>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 46>

<item 47>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 47>

<item 48>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 48>

<item 49>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 49>

<item 50>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 50>
=== END ITEM id=89309f606c539d59 ===
