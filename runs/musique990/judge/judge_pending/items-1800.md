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

=== ITEM id=bc0e754749a514dc ===
Gold sentences and facts:
Sentence 0: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 0.0: Sylvester is a name derived from the Latin adjective silvestris meaning "wooded" or "wild".
  Fact 0.1: The Latin adjective silvestris derives from the noun silva meaning "woodland".
  Fact 0.2: Classical Latin spells this name with i.
  Fact 0.3: In Classical Latin, y represented a separate sound distinct from i.
  Fact 0.4: The y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 0.5: After the Classical period, y came to be pronounced as i.
  Fact 0.6: Spellings with Sylv- in place of Silv- date from after the Classical period.
Sentence 1: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 1.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance".
  Fact 1.1: Literacy increased during the Carolingian Renaissance.
  Fact 1.2: Development in the arts increased during the Carolingian Renaissance.
  Fact 1.3: Development in architecture increased during the Carolingian Renaissance.
  Fact 1.4: Development in jurisprudence increased during the Carolingian Renaissance.
  Fact 1.5: Liturgical studies developed during the Carolingian Renaissance.
  Fact 1.6: Scriptural studies developed during the Carolingian Renaissance.
  Fact 1.7: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 1.8: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 1.9: Charlemagne's chancery made use of a new script today known as Carolingian minuscule.
  Fact 1.10: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 1.11: Charlemagne sponsored changes in church liturgy.
  Fact 1.12: Charlemagne imposed the Roman form of church service on his domains.
  Fact 1.13: Charlemagne sponsored the use of the Gregorian chant in liturgical music for the churches.
  Fact 1.14: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 1.15: The copying and dissemination of basic works was done with the aim of encouraging learning.
  Fact 1.16: New works on religious topics were produced.
  Fact 1.17: New schoolbooks were produced.
  Fact 1.18: Grammarians of the period modified the Latin language from the Classical Latin of the Roman Empire into a more flexible form.
  Fact 1.19: The modified Latin was made to fit the needs of the church and government.
  Fact 1.20: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
Sentence 2: In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present - day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne emperor, restoring the title in the West for the first time in over three centuries.
  Fact 2.0: In 768, Pepin's son Charlemagne became King of the Franks.
  Fact 2.1: Charlemagne began an extensive expansion of the realm.
  Fact 2.2: The realm eventually incorporated the territories of present-day France, Germany, northern Italy, and beyond.
  Fact 2.3: Charlemagne linked the Frankish kingdom with Papal lands.
  Fact 2.4: On Christmas Day of 800, Pope Leo III crowned Charlemagne emperor.
  Fact 2.5: The coronation restored the title of emperor in the West for the first time in over three centuries.

Retrieved items:
<item 1>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 1>

<item 2>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 2>

<item 3>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774, and Holy Roman Emperor from 800. He united much of western and central Europe during the early Middle Ages. He was the first recognized emperor to
rule from western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the
Carolingian Empire. He was later invalidly canonized by the antipope Paschal III.
</item 3>

<item 4>
Holy Roman Empire
In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present -
day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne
emperor, restoring the title in the West for the first time in over three centuries.
</item 4>

<item 5>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 5>

<item 6>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the
fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
</item 6>

<item 7>
Switzerland
In the Early Middle Ages, from the end of the 4th century, the western extent of modern-day Switzerland was part of the territory of the Kings of the
Burgundians. The Alemanni settled the Swiss plateau in the 5th century and the valleys of the Alps in the 8th century, forming Alemannia. Modern-day Switzerland
was therefore then divided between the kingdoms of Alemannia and Burgundy. The entire region became part of the expanding Frankish Empire in the 6th century,
following Clovis I's victory over the Alemanni at Tolbiac in 504 AD, and later Frankish domination of the Burgundians.
</item 7>

<item 8>
Middle Ages
The coronation of Charlemagne as emperor on Christmas Day 800 is regarded as a turning point in medieval history, marking a return of the Western Roman Empire,
since the new emperor ruled over much of the area previously controlled by the western emperors. It also marks a change in Charlemagne's relationship with the
Byzantine Empire, as the assumption of the imperial title by the Carolingians asserted their equivalence to the Byzantine state. There were several differences
between the newly established Carolingian Empire and both the older Western Roman Empire and the concurrent Byzantine Empire. The Frankish lands were rural in
character, with only a few small cities. Most of the people were peasants settled on small farms. Little trade existed and much of that was with the British
Isles and Scandinavia, in contrast to the older Roman Empire with its trading networks centred on the Mediterranean. The empire was administered by an itinerant
court that travelled with the emperor, as well as approximately 300 imperial officials called counts, who administered the counties the empire had been divided
into. Clergy and local bishops served as officials, as well as the imperial officials called missi dominici, who served as roving inspectors and
troubleshooters.
</item 8>

<item 9>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 9>

<item 10>
Holy Roman Emperor
Emperor of the Holy Roman Empire Romanorum Imperator Imperial Double - headed Reichsadler used by the Habsburg emperors of the early modern period Last in
Office Francis II 5 July 1792 -- 6 August 1806 Details Style His Imperial Majesty First monarch Charlemagne Last monarch Francis II Formation 25 December 800
Abolition 6 August 1806 Appointer see Coronation of the Holy Roman Emperor
</item 10>
=== END ITEM id=bc0e754749a514dc ===

=== ITEM id=f89f91da77a51836 ===
Gold sentences and facts:
Sentence 0: Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The film received a PG-13 rating by the MPAA.
  Fact 0.0: Pizza Man is a 1991 comedy film.
  Fact 0.1: Pizza Man stars Bill Maher.
  Fact 0.2: Pizza Man stars Annabelle Gurwitch.
  Fact 0.3: Pizza Man was written by J.F. Lawton.
  Fact 0.4: Pizza Man was directed by J.F. Lawton.
  Fact 0.5: J.F. Lawton was credited in the film as J.D. Athens.
  Fact 0.6: Pizza Man received a PG-13 rating by the MPAA.
Sentence 1: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017 - 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
  Fact 1.0: Season 1 had 20 episodes, first aired February 21, 2003 and last aired September 26, 2003.
  Fact 1.1: Season 2 had 23 episodes, first aired January 16, 2004 and last aired November 5, 2004.
  Fact 1.2: Season 3 had 23 episodes, first aired February 18, 2005 and last aired November 4, 2005.
  Fact 1.3: Season 4 had 24 episodes, first aired February 17, 2006 and last aired November 17, 2006.
  Fact 1.4: Season 5 had 24 episodes, first aired February 16, 2007 and last aired November 2, 2007.
  Fact 1.5: Season 6 had 27 episodes, first aired January 11, 2008 and last aired November 14, 2008.
  Fact 1.6: Season 7 had 31 episodes, first aired February 20, 2009 and last aired October 16, 2009.
  Fact 1.7: Season 8 had 25 episodes, first aired February 19, 2010 and last aired November 12, 2010.
  Fact 1.8: Season 9 had 35 episodes, first aired January 14, 2011 and last aired November 11, 2011.
  Fact 1.9: Season 10 had 35 episodes, first aired January 13, 2012 and last aired November 16, 2012.
  Fact 1.10: Season 11 had 35 episodes, first aired January 18, 2013 and last aired November 22, 2013.
  Fact 1.11: Season 12 had 35 episodes, first aired January 17, 2014 and last aired November 21, 2014.
  Fact 1.12: Season 13 had 35 episodes, first aired January 9, 2015 and last aired November 20, 2015.
  Fact 1.13: Season 14 had 38 episodes, first aired January 15, 2016 and last aired November 11, 2016.
  Fact 1.14: Season 15 had 35 episodes, first aired January 20, 2017 and last aired November 17, 2017.
  Fact 1.15: Season 16 has episodes listed as TBA, first aired January 19, 2018, and its last airing is TBA.

Retrieved items:
<item 1>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 1>

<item 2>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 2>

<item 3>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 3>

<item 4>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 4>

<item 5>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 5>

<item 6>
Pizza Man
Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The
film received a PG-13 rating by the MPAA.
</item 6>

<item 7>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 7>

<item 8>
Jersey Shore (TV series)
Jersey Shore is an American reality television series which ran on MTV from December 3, 2009 to December 20, 2012 in the United States. The series follows the
lives of eight housemates spending their summer at the Jersey Shore in the U.S. state of New Jersey. Season 2 followed the cast escaping the cold northeast
winter to Miami Beach, Florida, with Season 3 returning to the Jersey Shore. The fourth season, filmed in Italy, premiered on August 4, 2011. The show returned
for a fifth season, at Seaside Heights, New Jersey on January 5, 2012. The fifth - season finale aired on March 15, 2012. On March 19, 2012, MTV confirmed that
the series would return for their sixth season. On August 30, 2012, MTV announced that the Jersey Shore would end after the sixth season, which premiered on
October 4. The series finale aired on December 20, 2012.
</item 8>
=== END ITEM id=f89f91da77a51836 ===

=== ITEM id=87ee38a0f65f58e1 ===
Gold sentences and facts:
Sentence 0: Love in Pawn is a 1953 British comedy film directed by Charles Saunders and starring Bernard Braden and Barbara Kelly.
  Fact 0.0: Love in Pawn is a 1953 British comedy film.
  Fact 0.1: Love in Pawn was directed by Charles Saunders.
  Fact 0.2: Love in Pawn stars Bernard Braden.
  Fact 0.3: Love in Pawn stars Barbara Kelly.
Sentence 1: B-And-B was a British sitcom starring Bernard Braden, his wife Barbara Kelly and their daughter Kim Braden. It was written by Michael Pertwee, and aired for a pilot and one series in 1968.
  Fact 1.0: B-And-B was a British sitcom.
  Fact 1.1: B-And-B starred Bernard Braden.
  Fact 1.2: B-And-B starred Barbara Kelly, the wife of Bernard Braden.
  Fact 1.3: B-And-B starred Kim Braden, the daughter of Bernard Braden and Barbara Kelly.
  Fact 1.4: B-And-B was written by Michael Pertwee.
  Fact 1.5: B-And-B aired for a pilot and one series.
  Fact 1.6: B-And-B aired in 1968.

Retrieved items:
<item 1>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 1>

<item 2>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 2>

<item 3>
Love in Pawn
Love in Pawn is a 1953 British comedy film directed by Charles Saunders and starring Bernard Braden and Barbara Kelly.
</item 3>

<item 4>
Theo Carver
The character was created by then head writer Dena Higley and introduced as the newborn son of Salem's mayor Abe Carver and his doctor wife, Lexie Carver. Child
actors, Chase and Tyler Johnson appeared in the role from 2003 to 2004, Kavi Faquir from 2006 to 2007, and Amyrh Harris in 2007. In 2008, child actor Terrell
Ransom, Jr. stepped into the role as the character was diagnosed with autism. Theo's autism diagnosis proved to be the character's most significant storyline as
well as his close friendship with Ciara Brady. Ransom was beloved by fans and critics and also earned two Young Artist Award nominations for his portrayal of
Theo.
</item 4>

<item 5>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 5>

<item 6>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 6>

<item 7>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 7>

<item 8>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 8>

<item 9>
Tyler Lepley
Tyler Lepley (March 24, 1987) is an American actor, best known for his portrayal of Benjamin ``Benny ''Young on the Tyler Perry produced The Have and the Have
Nots; which is the first scripted television series to air on the Oprah Winfrey Network.
</item 9>

<item 10>
B-And-B
B-And-B was a British sitcom starring Bernard Braden, his wife Barbara Kelly and their daughter Kim Braden. It was written by Michael Pertwee, and aired for a
pilot and one series in 1968.
</item 10>
=== END ITEM id=87ee38a0f65f58e1 ===
