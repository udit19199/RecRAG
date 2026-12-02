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

This file has 4 items.

=== ITEM id=49bf87797504c4bc ===
Gold sentences and facts:
Sentence 0:  He succeeded his brothers Eric IV Plovpenning and Abel of Denmark on the throne.
  Fact 0.0: The person in this sentence succeeded his brothers Eric IV Plovpenning and Abel of Denmark on the throne.
Sentence 1: Eric IV, also known as Eric Ploughpenny or Eric Plowpenny (Danish: "Erik Plovpenning" ), (  1216 – 10 August 1250) was king of Denmark from 1241 until his death in 1250.
  Fact 1.0: Eric IV is also known as Eric Ploughpenny.
  Fact 1.1: Eric IV is also known as Eric Plowpenny.
  Fact 1.2: Eric IV's Danish name is Erik Plovpenning.
  Fact 1.3: Eric IV's dates are 1216 to 10 August 1250.
  Fact 1.4: Eric IV was king of Denmark from 1241.
  Fact 1.5: Eric IV was king of Denmark until his death in 1250.

Retrieved items:
<item 1>
House of Hanover
The House of Hanover (or the Hanoverians ; German: "Haus Hannover" ) is a German royal dynasty that ruled the Electorate and then the Kingdom of Hanover, and
that also provided monarchs of Great Britain and Ireland from 1714 and ruled the United Kingdom until the death of Queen Victoria in 1901.

 Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
</item 1>

<item 2>
Copsi
Copsi (or Copsig; Old English: "Cōpsige" ) [died 1067] was a Northumbrian magnate in late Anglo-Saxon England.

 He was a supporter of Tostig, and was exiled along with him in 1065.

 Copsi soon fled to Orkney (then a part of Norway).

 The next year (1066), he joined Tostig at Sandwich, in Kent, with 17 ships.

 Copsi survived Tostig's defeat at Stamford Bridge, and when William the Conqueror prevailed at Hastings he travelled, in March 1067, to pay William homage at
Barking (where William was staying while his tower was being constructed in London).

 In return, William made Copsi earl of Northumbria and sent him back to York.

 Copsi's rule lasted a mere five weeks, at which time he was murdered by Osulf, son of Eadulf III of the ancient Bernician family which had historically
governed the area from Bamburgh, at Newburn-upon-Tyne.
</item 2>

<item 3>
Frederick I, Holy Roman Emperor
Frederick I (German: "Friedrich I" , Italian: "Federico I" ; 1122 – 10 June 1190), also known as Frederick Barbarossa (Italian: "Federico Barbarossa" ), was the
Holy Roman Emperor from 1155 until his death.

 He was elected King of Germany at Frankfurt on 4 March 1152 and crowned in Aachen on 9 March 1152.

 He became King of Italy in 1155 and was crowned Roman Emperor by Pope Adrian IV on 18 June 1155.

 Two years later, the term "sacrum " ("holy") first appeared in a document in connection with his Empire.

 He was later formally crowned King of Burgundy, at Arles on 30 June 1178.

 He was named "Barbarossa " by the northern Italian cities which he attempted to rule: Barbarossa means "red beard" in Italian; in German, he was known as
"Kaiser Rotbart ", which has the same meaning.
</item 3>

<item 4>
House of Oldenburg
The House of Oldenburg is a European dynasty of North German origin.

 It is one of Europe's most influential royal houses, with branches that rule or have ruled in Denmark, Iceland, Greece, Norway, Russia, Sweden, Schleswig,
Holstein, and Oldenburg.

 The current Queen of Denmark and King of Norway, the former King of Greece, the consorts of Greece and the United Kingdom, as well as the first twelve names in
the line of succession to the British throne, are all patrilineal members of the Glücksburg branch of this house.
</item 4>

<item 5>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion.

 Under common law, the Crown is inherited by a sovereign's children or by a childless sovereign's nearest collateral line.

 The Bill of Rights 1689 and the Act of Settlement 1701, restrict succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that
are in "communion with the Church of England".

 Spouses of Roman Catholics were disqualified from 1689 until the law was amended in 2015.

 Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 5>

<item 6>
Eric II of Denmark
Eric II the Memorable (Danish: "Erik II Emune" ) (  1090 – 18 September 1137) was king of Denmark between 1134 and 1137.

 Eric was an illegitimate son of Eric I of Denmark, who ruled Denmark from 1095 to 1103.

 Eric the Memorable rebelled against his uncle Niels of Denmark, and was declared king in 1134.

 He punished his adversaries severely, and rewarded his supporters handsomely.

 He was killed by a subject in 1137 and was promptly succeeded by his nephew Eric III of Denmark.
</item 6>

<item 7>
The entries survey monarchs, dynasties, and succession systems. Hawaiʻi’s Kalākaua, its last king, revived public hula and Hawaiian culture. Hanover ruled
Britain from 1714 until Victoria’s death; Hanover and Oldenburg branches remain linked to European royal families. Calenberg became Hanover’s core, while
Hanover’s Ernest Augustus inherited its throne in 1837 under Salic law. Other topics include Silesian Bernstadt, Tus
</item 7>

<item 8>
Søren Kierkegaard
Søren Aabye Kierkegaard ( or ; ] ; 5 May 1813 – 11 November 1855) was a Danish philosopher, theologian, poet, social critic and religious author who is widely
considered to be the first existentialist philosopher.

 He wrote critical texts on organized religion, Christendom, morality, ethics, psychology, and the philosophy of religion, displaying a fondness for metaphor,
irony and parables. Much of his philosophical work deals with the issues of how one lives as a "single individual", giving priority to concrete human reality
over abstract thinking and highlighting the importance of personal choice and commitment.

 He was against literary critics who defined idealist intellectuals and philosophers of his time, and thought that Swedenborg, Hegel, Goethe, Fichte, Schelling,
Schlegel and Hans Christian Andersen were all "understood" far too quickly by "scholars".
</item 8>

<item 9>
Prince Christian of Hanover (born 1985)
Prince Christian of Hanover (Christian Heinrich Clemens Paul Frank Peter Welf Wilhelm-Ernst Friedrich Franz Prince of Hanover, Duke of Brunswick and Lüneburg;
born 1 June 1985) is the younger son of Ernst August, Prince of Hanover, and his first wife Chantal Hochuli.

 He is the second in the line of succession to the former Hanoverian throne, after his elder brother Prince Ernst August.

 As a descendant of George III of the United Kingdom, Christian is also in the line of succession to the British throne.
</item 9>

<item 10>
Harald II of Denmark
Harald II of Denmark (died 1018) was King of Denmark from 1014 until his death in 1018.

 He was the youngest son of Sweyn Forkbeard and Gunhild of Wenden, and was regent while his father was fighting Ethelred the Unready in England.

 He inherited the Danish throne in 1014, and held it while his brother, the later king Cnut the Great conquered England.

 After his death in 1018, he was succeeded by Cnut the Great.

 Little detail is known about Harald II.
</item 10>

<item 11>
Harald II ruled Denmark (1014–18), succeeding father Sweyn Forkbeard while brother Cnut conquered England; Cnut succeeded him. Christopher I (1252–59), son of
Valdemar II, succeeded Abel. Epirus’s Ptolemy briefly ruled after Pyrrhus II, dying on campaign (or assassinated); niece Deidamia followed. Chu’s King Kang
(559–545 BC) fought Jin and Wu; son Jia’ao succeeded
</item 11>

<item 12>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 12>

<item 13>
King Kang of Chu
King Kang of Chu (, died 545 BC) was from 559 to 545 BC the king of Chu, a major power during the Spring and Autumn period of ancient China.

 Born Xiong Zhao (), he succeeded his father King Gong of Chu.

 His reign was marked by constant wars with Jin, Chu's traditional enemy, and Wu, its new enemy.

 He ruled for 15 years and was succeeded by his son, Jia'ao, who would four years later be murdered by King Kang's younger brother King Ling of Chu.
</item 13>

<item 14>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 14>

<item 15>
Line of succession to the former Romanian throne
The succession order to the throne of the Romanian monarchy, abolished since 1947, was regulated by the monarchical constitution of 1923 and the 1884 Law of the
Romanian Royal House Rules enacted pursuant to the 1866 Constitution of Romania which had confirmed the enthronement of Prince Karl (Carol) of
Hohenzollern-Sigmaringen.

 The defunct 1923 Constitution stipulated Salic law, according to which the throne was hereditary in King Carol I's legitimate descent and, if his male issue
failed, in the descent of his brothers of the Sigmaringen princely branch of the House of Hohenzollern, according to agnatic primogeniture and to the perpetual
exclusion of females and their descendants.

 The last monarch to reign in Romania was King Michael I, who was born in 1921, abdicated his throne on 30 December 1947 under coercion, and went into exile in
Switzerland.
</item 15>

<item 16>
Constance, Queen of Sicily
Constance (2 November 1154 – 27 November 1198) was Queen regnant of Sicily in 1194–98, jointly with her spouse from 1194 to 1197, and with her infant son
Frederick II, Holy Roman Emperor, in 1198, as the heiress of the Norman kings of Sicily.

 She was also Holy Roman Empress by marriage to Henry VI, Holy Roman Emperor.
</item 16>

<item 17>
Eric III of Denmark
Eric III Lamb (Danish: "Erik III Lam" ) (  1120 – 27 August 1146) was the King of Denmark from 1137 until 1146.

 He was the grandson of Eric I of Denmark and the nephew of Eric II of Denmark, whom he succeeded on the throne.

 He abdicated in 1146, as the first and only Danish monarch to do so.

 His succession led to a period of civil war between Sweyn III, Canute V, and Valdemar I.
</item 17>

<item 18>
Christopher I of Denmark
Christopher I (Danish: "Christoffer I" ) (1219 – 29 May 1259) was King of Denmark between 1252 and 1259.

 He was the son of Valdemar II of Denmark by his wife, Infanta Berengária of Portugal.

 He succeeded his brothers Eric IV Plovpenning and Abel of Denmark on the throne.

 Christopher was elected King upon the death of his older brother Abel in the summer of 1252.

 He was crowned at Lund Cathedral on Christmas Day 1252.
</item 18>

<item 19>
Eric IV of Denmark
Eric IV, also known as Eric Ploughpenny or Eric Plowpenny (Danish: "Erik Plovpenning" ), (  1216 – 10 August 1250) was king of Denmark from 1241 until his death
in 1250.

 He was the son of King Valdemar II by his wife, Berengaria of Portugal, and brother of King Abel and King Christopher I.
</item 19>

<item 20>
University of Copenhagen
The University of Copenhagen (UCPH) (Danish: "Københavns Universitet" ) is the oldest university and research institution in Denmark.

 Founded in 1479 as a studium generale, it is the second oldest institution for higher education in Scandinavia after Uppsala University (1477).

 The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.

 The university has four campuses located in and around Copenhagen, with the headquarters located in central Copenhagen.

 Most courses are taught in Danish; however, many courses are also offered in English and a few in German.

 The university has several thousands of foreign students, about half of whom come from Nordic countries.
</item 20>
=== END ITEM id=49bf87797504c4bc ===

=== ITEM id=d63fa2b424080524 ===
Gold sentences and facts:
Sentence 0: NCAA Men 's National Collegiate Volleyball Championship Sport College indoor volleyball Founded 1970 No. of teams 6 ( as of 2014 ) Country United States Most recent champion ( s ) Ohio State 2 ( 3 ) TV partner ( s ) ESPNU Official website NCAA.com
  Fact 0.0: The NCAA Men's National Collegiate Volleyball Championship is a college indoor volleyball event.
  Fact 0.1: The NCAA Men's National Collegiate Volleyball Championship was founded in 1970.
  Fact 0.2: The NCAA Men's National Collegiate Volleyball Championship had 6 teams as of 2014.
  Fact 0.3: The NCAA Men's National Collegiate Volleyball Championship is held in the United States.
  Fact 0.4: Ohio State is listed as the most recent champion, with a count of 2 (3).
  Fact 0.5: The TV partner of the NCAA Men's National Collegiate Volleyball Championship is ESPNU.
  Fact 0.6: The official website of the NCAA Men's National Collegiate Volleyball Championship is NCAA.com.
Sentence 1: NCAA Men 's National Collegiate Volleyball Championship Year Site ( Host ) Host Arena Final Third Place Final / Other participants Winner Score Runner - up Third Place Score Fourth Place 1970 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 24 -- 1 ) 3 -- 0 Long Beach State UC Santa Barbara 2 -- 0 Ball State 1971 Details UCLA ( 29 -- 1 ) 3 -- 2 UC Santa Barbara Ball State 2 -- 0 Springfield 1972 Details Muncie , Indiana ( Ball State ) Irving Gymnasium UCLA ( 27 -- 7 ) 3 -- 2 San Diego State Ball State 2 -- 0 UC Santa Barbara 1973 Details San Diego ( San Diego State ) Peterson Gym San Diego State ( 21 -- 5 ) 3 -- 1 Long Beach State Ball State 2 -- 0 Army Details Santa Barbara , California ( UCSB ) Robertson Gymnasium UCLA ( 30 -- 5 ) 3 -- 2 UC Santa Barbara Ball State 2 -- 1 Springfield Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 27 -- 8 ) 3 -- 1 UC Santa Barbara Ohio State 2 -- 0 Yale 1976 Details Muncie , Indiana ( Ball State ) Irving Gymnasium UCLA ( 15 -- 2 ) 3 -- 0 Pepperdine Ohio State 2 -- 0 Springfield 1977 Details Los Angeles ( UCLA ) Pauley Pavilion USC ( 18 -- 1 ) 3 -- 1 Ohio State Pepperdine 2 -- 0 Rutgers -- Newark 1978 Details Columbus , Ohio ( Ohio State ) St. John Arena Pepperdine ( 21 -- 4 ) 3 -- 2 UCLA Ohio State 2 -- 0 Rutgers -- Newark 1979 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 30 -- 0 ) 3 -- 1 USC Rutgers -- Newark 3 -- 2 Ball State 1980 Details Muncie , Indiana ( Ball State ) Irving Gymnasium USC ( 22 -- 6 ) 3 -- 1 UCLA Ohio State 3 -- 0 Rutgers -- Newark 1981 Details Santa Barbara , California ( UCSB ) UCSB Events Center UCLA ( 32 -- 3 ) 3 -- 2 USC Penn State 3 -- 1 Ohio State 1982 Details University Park , Pennsylvania ( Penn State ) Rec Hall UCLA ( 29 -- 0 ) 3 -- 0 Penn State USC 2 -- 1 Ohio State Details Columbus , Ohio ( Ohio State ) St. John Arena UCLA ( 27 -- 4 ) 3 -- 0 Pepperdine Ohio State 3 -- 1 Penn State 1984 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 38 -- 0 ) 3 -- 1 Pepperdine George Mason 3 -- 0 Ball State 1985 Details Pepperdine ( 25 -- 2 ) 3 -- 2 USC George Mason 3 -- 0 Ball State 1986 Details University Park , Pennsylvania ( Penn State ) Rec Hall Pepperdine ( 22 -- 7 ) 3 -- 2 USC Penn State 3 -- 0 Ohio State Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 28 -- 3 ) 3 -- 0 USC Penn State 3 -- 0 Ohio State 1988 Details Fort Wayne , Indiana ( IPFW ) ACWMC USC ( 34 -- 4 ) 3 -- 2 UC Santa Barbara Ball State 3 -- 1 George Mason 1989 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 29 -- 5 ) 3 -- 1 Stanford Penn State 3 -- 0 Ball State 1990 Details Fairfax , Virginia ( George Mason ) Patriot Center USC ( 26 -- 7 ) 3 -- 1 Long Beach State Ball State 3 -- 1 Rutgers -- Newark 1991 Details Honolulu , HI ( Hawaii ) Neal S. Blaisdell Center Long Beach State ( 31 -- 4 ) 3 -- 1 USC IPFW 3 -- 1 Penn State 1992 Details Muncie , Indiana ( Ball State ) John E. Worthen Arena Pepperdine ( 24 -- 4 ) 3 -- 0 Stanford Penn State 3 -- 0 IPFW 1993 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 24 -- 3 ) 3 -- 0 Cal State Northridge Penn State 3 -- 2 Ohio State 1994 Details Fort Wayne , Indiana ( IPFW ) ACWMC Penn State ( 26 -- 3 ) 3 -- 2 UCLA Ball State 3 -- 0 IPFW 1995 Details Springfield , Massachusetts ( Springfield ) Springfield Civic Center UCLA ( 31 -- 1 ) 3 -- 0 Penn State Ball State 3 -- 1 Hawaii Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 26 -- 5 ) 3 -- 2 Hawaii Lewis and Penn State 1997 Details Columbus , Ohio ( Ohio State ) St. John Arena Stanford ( 27 -- 4 ) 3 -- 2 UCLA Ball State and Penn State 1998 Details Honolulu , HI ( Hawaii ) Stan Sheriff Center UCLA ( 28 -- 4 ) 3 -- 0 Pepperdine Lewis and Princeton 1999 Details Los Angeles ( UCLA ) Pauley Pavilion BYU ( 30 -- 1 ) 3 -- 0 Long Beach State IPFW and Penn State 2000 Details Fort Wayne , Indiana ( IPFW ) ACWMC UCLA ( 29 -- 5 ) 3 -- 0 Ohio State Penn State and Pepperdine 2001 Details Long Beach , California ( Long Beach State ) The Pyramid BYU ( 23 -- 4 ) 3 -- 0 UCLA Ohio State and Penn State 2002 Details University Park , Pennsylvania ( Penn State ) Rec Hall Hawaii ( 24 -- 8 ) † 3 -- 1 Pepperdine Ball State and Penn State 2003 Details Long Beach , California ( Long Beach State ) The Pyramid Lewis ( 29 -- 6 ) † 3 -- 2 BYU Penn State and Pepperdine Details Honolulu , HI ( Hawaii ) Stan Sheriff Center BYU ( 29 -- 4 ) 3 -- 2 Long Beach State Lewis and Penn State 2005 Details Los Angeles ( UCLA ) Pauley Pavilion Pepperdine ( 25 -- 2 ) 3 -- 2 UCLA Ohio State and Penn State 2006 Details University Park , Pennsylvania ( Penn State ) Rec Hall UCLA ( 26 -- 12 ) 3 -- 0 Penn State UC Irvine and IPFW 2007 Details Columbus , Ohio ( Ohio State ) St. John Arena UC Irvine ( 29 -- 5 ) 3 -- 1 IPFW Penn State and Pepperdine 2008 Details Irvine , California ( UC Irvine ) Bren Events Center Penn State ( 30 -- 1 ) 3 -- 1 Pepperdine Long Beach State and Ohio State 2009 Details Provo , Utah ( BYU ) Smith Fieldhouse UC Irvine ( 27 -- 5 ) 3 -- 2 USC ( 21 -- 11 ) Ohio State and Penn State Details Stanford , California ( Stanford ) Maples Pavilion Stanford ( 24 -- 6 ) 3 -- 0 Penn State ( 24 -- 8 ) Cal State Northridge and Ohio State 2011 Details University Park , Pennsylvania ( Penn State ) Rec Hall Ohio State ( 26 -- 6 ) 3 -- 2 UC Santa Barbara ( 18 -- 15 ) Penn State and USC 2012 Details Los Angeles ( USC ) Galen Center UC Irvine ( 26 -- 5 ) 3 -- 0 USC ( 24 -- 6 ) Lewis and Penn State 2013 Details Los Angeles ( UCLA ) Pauley Pavilion UC Irvine ( 25 -- 7 ) 3 -- 0 BYU ( 26 -- 5 ) Loyola Chicago and Penn State 2014 Details Chicago ( Loyola Chicago ) Gentile Arena Loyola Chicago ( 29 - 1 ) 3 - 1 Stanford ( 24 - 9 ) 3rd -- BYU and Penn State 5th -- Lewis and Erskine 2015 Details Stanford , California ( Stanford ) Maples Pavilion Loyola Chicago ( 28 - 2 ) 3 - 2 Lewis ( 27 - 4 ) 3rd -- UC Irvine and Penn State 5th -- Hawaii and Pfeiffer 2016 Details University Park , Pennsylvania ( Penn State ) Rec Hall Ohio State ( 31 - 2 ) 3 - 0 BYU ( 27 - 4 ) 3rd -- UCLA and Long Beach State 5th -- Erskine and George Mason 2017 Details Columbus , Ohio ( Ohio State ) St. John Arena Ohio State ( 32 -- 2 ) 3 - 0 BYU ( 26 - 5 ) 3rd -- Hawaii and Long Beach State 5th -- Barton and Penn State 2018 Details Los Angeles ( UCLA ) Pauley Pavilion 2019 Details Long Beach , California ( Long Beach State ) The Pyramid 2020 Details Fairfax , Virginia ( George Mason ) EagleBank Arena 2021 Details Columbus , Ohio ( Ohio State ) Covelli Arena 2022 Details Los Angeles ( UCLA ) Pauley Pavilion
  Fact 1.0: In 1970, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.1: In 1970, UCLA (24-1) won the final 3-0 over runner-up Long Beach State.
  Fact 1.2: In 1970, third place went to UC Santa Barbara, with a third-place score of 2-0.
  Fact 1.3: In 1970, fourth place went to Ball State.
  Fact 1.4: In 1971, UCLA (29-1) won the final 3-2 over runner-up UC Santa Barbara.
  Fact 1.5: In 1971, third place went to Ball State, with a third-place score of 2-0.
  Fact 1.6: In 1971, fourth place went to Springfield.
  Fact 1.7: In 1972, the championship was held in Muncie, Indiana (host Ball State) at Irving Gymnasium.
  Fact 1.8: In 1972, UCLA (27-7) won the final 3-2 over runner-up San Diego State.
  Fact 1.9: In 1972, third place went to Ball State, with a third-place score of 2-0.
  Fact 1.10: In 1972, fourth place went to UC Santa Barbara.
  Fact 1.11: In 1973, the championship was held in San Diego (host San Diego State) at Peterson Gym.
  Fact 1.12: In 1973, San Diego State (21-5) won the final 3-1 over runner-up Long Beach State.
  Fact 1.13: In 1973, third place went to Ball State, with a third-place score of 2-0.
  Fact 1.14: In 1973, fourth place went to Army.
  Fact 1.15: In an unlabeled row after 1973, the championship was held in Santa Barbara, California (host UCSB) at Robertson Gymnasium.
  Fact 1.16: In that unlabeled row, UCLA (30-5) won the final 3-2 over runner-up UC Santa Barbara.
  Fact 1.17: In that unlabeled row, third place went to Ball State, with a third-place score of 2-1.
  Fact 1.18: In that unlabeled row, fourth place went to Springfield.
  Fact 1.19: In an unlabeled row after the Santa Barbara row, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.20: In that unlabeled row, UCLA (27-8) won the final 3-1 over runner-up UC Santa Barbara.
  Fact 1.21: In that unlabeled row, third place went to Ohio State, with a third-place score of 2-0.
  Fact 1.22: In that unlabeled row, fourth place went to Yale.
  Fact 1.23: In 1976, the championship was held in Muncie, Indiana (host Ball State) at Irving Gymnasium.
  Fact 1.24: In 1976, UCLA (15-2) won the final 3-0 over runner-up Pepperdine.
  Fact 1.25: In 1976, third place went to Ohio State, with a third-place score of 2-0.
  Fact 1.26: In 1976, fourth place went to Springfield.
  Fact 1.27: In 1977, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.28: In 1977, USC (18-1) won the final 3-1 over runner-up Ohio State.
  Fact 1.29: In 1977, third place went to Pepperdine, with a third-place score of 2-0.
  Fact 1.30: In 1977, fourth place went to Rutgers-Newark.
  Fact 1.31: In 1978, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.32: In 1978, Pepperdine (21-4) won the final 3-2 over runner-up UCLA.
  Fact 1.33: In 1978, third place went to Ohio State, with a third-place score of 2-0.
  Fact 1.34: In 1978, fourth place went to Rutgers-Newark.
  Fact 1.35: In 1979, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.36: In 1979, UCLA (30-0) won the final 3-1 over runner-up USC.
  Fact 1.37: In 1979, third place went to Rutgers-Newark, with a third-place score of 3-2.
  Fact 1.38: In 1979, fourth place went to Ball State.
  Fact 1.39: In 1980, the championship was held in Muncie, Indiana (host Ball State) at Irving Gymnasium.
  Fact 1.40: In 1980, USC (22-6) won the final 3-1 over runner-up UCLA.
  Fact 1.41: In 1980, third place went to Ohio State, with a third-place score of 3-0.
  Fact 1.42: In 1980, fourth place went to Rutgers-Newark.
  Fact 1.43: In 1981, the championship was held in Santa Barbara, California (host UCSB) at the UCSB Events Center.
  Fact 1.44: In 1981, UCLA (32-3) won the final 3-2 over runner-up USC.
  Fact 1.45: In 1981, third place went to Penn State, with a third-place score of 3-1.
  Fact 1.46: In 1981, fourth place went to Ohio State.
  Fact 1.47: In 1982, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.48: In 1982, UCLA (29-0) won the final 3-0 over runner-up Penn State.
  Fact 1.49: In 1982, third place went to USC, with a third-place score of 2-1.
  Fact 1.50: In 1982, fourth place went to Ohio State.
  Fact 1.51: In an unlabeled row, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.52: In that unlabeled row, UCLA (27-4) won the final 3-0 over runner-up Pepperdine.
  Fact 1.53: In that unlabeled row, third place went to Ohio State, with a third-place score of 3-1.
  Fact 1.54: In that unlabeled row, fourth place went to Penn State.
  Fact 1.55: In 1984, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.56: In 1984, UCLA (38-0) won the final 3-1 over runner-up Pepperdine.
  Fact 1.57: In 1984, third place went to George Mason, with a third-place score of 3-0.
  Fact 1.58: In 1984, fourth place went to Ball State.
  Fact 1.59: In 1985, Pepperdine (25-2) won the final 3-2 over runner-up USC.
  Fact 1.60: In 1985, third place went to George Mason, with a third-place score of 3-0.
  Fact 1.61: In 1985, fourth place went to Ball State.
  Fact 1.62: In 1986, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.63: In 1986, Pepperdine (22-7) won the final 3-2 over runner-up USC.
  Fact 1.64: In 1986, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.65: In 1986, fourth place went to Ohio State.
  Fact 1.66: In an unlabeled row, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.67: In that unlabeled row, UCLA (28-3) won the final 3-0 over runner-up USC.
  Fact 1.68: In that unlabeled row, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.69: In that unlabeled row, fourth place went to Ohio State.
  Fact 1.70: In 1988, the championship was held in Fort Wayne, Indiana (host IPFW) at ACWMC.
  Fact 1.71: In 1988, USC (34-4) won the final 3-2 over runner-up UC Santa Barbara.
  Fact 1.72: In 1988, third place went to Ball State, with a third-place score of 3-1.
  Fact 1.73: In 1988, fourth place went to George Mason.
  Fact 1.74: In 1989, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.75: In 1989, UCLA (29-5) won the final 3-1 over runner-up Stanford.
  Fact 1.76: In 1989, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.77: In 1989, fourth place went to Ball State.
  Fact 1.78: In 1990, the championship was held in Fairfax, Virginia (host George Mason) at Patriot Center.
  Fact 1.79: In 1990, USC (26-7) won the final 3-1 over runner-up Long Beach State.
  Fact 1.80: In 1990, third place went to Ball State, with a third-place score of 3-1.
  Fact 1.81: In 1990, fourth place went to Rutgers-Newark.
  Fact 1.82: In 1991, the championship was held in Honolulu, HI (host Hawaii) at Neal S. Blaisdell Center.
  Fact 1.83: In 1991, Long Beach State (31-4) won the final 3-1 over runner-up USC.
  Fact 1.84: In 1991, third place went to IPFW, with a third-place score of 3-1.
  Fact 1.85: In 1991, fourth place went to Penn State.
  Fact 1.86: In 1992, the championship was held in Muncie, Indiana (host Ball State) at John E. Worthen Arena.
  Fact 1.87: In 1992, Pepperdine (24-4) won the final 3-0 over runner-up Stanford.
  Fact 1.88: In 1992, third place went to Penn State, with a third-place score of 3-0.
  Fact 1.89: In 1992, fourth place went to IPFW.
  Fact 1.90: In 1993, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.91: In 1993, UCLA (24-3) won the final 3-0 over runner-up Cal State Northridge.
  Fact 1.92: In 1993, third place went to Penn State, with a third-place score of 3-2.
  Fact 1.93: In 1993, fourth place went to Ohio State.
  Fact 1.94: In 1994, the championship was held in Fort Wayne, Indiana (host IPFW) at ACWMC.
  Fact 1.95: In 1994, Penn State (26-3) won the final 3-2 over runner-up UCLA.
  Fact 1.96: In 1994, third place went to Ball State, with a third-place score of 3-0.
  Fact 1.97: In 1994, fourth place went to IPFW.
  Fact 1.98: In 1995, the championship was held in Springfield, Massachusetts (host Springfield) at Springfield Civic Center.
  Fact 1.99: In 1995, UCLA (31-1) won the final 3-0 over runner-up Penn State.
  Fact 1.100: In 1995, third place went to Ball State, with a third-place score of 3-1.
  Fact 1.101: In 1995, fourth place went to Hawaii.
  Fact 1.102: In an unlabeled row between 1995 and 1997, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.103: In that unlabeled row, UCLA (26-5) won the final 3-2 over runner-up Hawaii.
  Fact 1.104: In that unlabeled row, Lewis and Penn State are listed as the remaining finishers, with no score.
  Fact 1.105: In 1997, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.106: In 1997, Stanford (27-4) won the final 3-2 over runner-up UCLA.
  Fact 1.107: In 1997, Ball State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.108: In 1998, the championship was held in Honolulu, HI (host Hawaii) at Stan Sheriff Center.
  Fact 1.109: In 1998, UCLA (28-4) won the final 3-0 over runner-up Pepperdine.
  Fact 1.110: In 1998, Lewis and Princeton are listed as the remaining finishers, with no score.
  Fact 1.111: In 1999, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.112: In 1999, BYU (30-1) won the final 3-0 over runner-up Long Beach State.
  Fact 1.113: In 1999, IPFW and Penn State are listed as the remaining finishers, with no score.
  Fact 1.114: In 2000, the championship was held in Fort Wayne, Indiana (host IPFW) at ACWMC.
  Fact 1.115: In 2000, UCLA (29-5) won the final 3-0 over runner-up Ohio State.
  Fact 1.116: In 2000, Penn State and Pepperdine are listed as the remaining finishers, with no score.
  Fact 1.117: In 2001, the championship was held in Long Beach, California (host Long Beach State) at The Pyramid.
  Fact 1.118: In 2001, BYU (23-4) won the final 3-0 over runner-up UCLA.
  Fact 1.119: In 2001, Ohio State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.120: In 2002, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.121: In 2002, Hawaii (24-8), marked with a dagger, won the final 3-1 over runner-up Pepperdine.
  Fact 1.122: In 2002, Ball State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.123: In 2003, the championship was held in Long Beach, California (host Long Beach State) at The Pyramid.
  Fact 1.124: In 2003, Lewis (29-6), marked with a dagger, won the final 3-2 over runner-up BYU.
  Fact 1.125: In 2003, Penn State and Pepperdine are listed as the remaining finishers, with no score.
  Fact 1.126: In an unlabeled row between 2003 and 2005, the championship was held in Honolulu, HI (host Hawaii) at Stan Sheriff Center.
  Fact 1.127: In that unlabeled row, BYU (29-4) won the final 3-2 over runner-up Long Beach State.
  Fact 1.128: In that unlabeled row, Lewis and Penn State are listed as the remaining finishers, with no score.
  Fact 1.129: In 2005, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.130: In 2005, Pepperdine (25-2) won the final 3-2 over runner-up UCLA.
  Fact 1.131: In 2005, Ohio State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.132: In 2006, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.133: In 2006, UCLA (26-12) won the final 3-0 over runner-up Penn State.
  Fact 1.134: In 2006, UC Irvine and IPFW are listed as the remaining finishers, with no score.
  Fact 1.135: In 2007, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.136: In 2007, UC Irvine (29-5) won the final 3-1 over runner-up IPFW.
  Fact 1.137: In 2007, Penn State and Pepperdine are listed as the remaining finishers, with no score.
  Fact 1.138: In 2008, the championship was held in Irvine, California (host UC Irvine) at Bren Events Center.
  Fact 1.139: In 2008, Penn State (30-1) won the final 3-1 over runner-up Pepperdine.
  Fact 1.140: In 2008, Long Beach State and Ohio State are listed as the remaining finishers, with no score.
  Fact 1.141: In 2009, the championship was held in Provo, Utah (host BYU) at Smith Fieldhouse.
  Fact 1.142: In 2009, UC Irvine (27-5) won the final 3-2 over runner-up USC (21-11).
  Fact 1.143: In 2009, Ohio State and Penn State are listed as the remaining finishers, with no score.
  Fact 1.144: In an unlabeled row between 2009 and 2011, the championship was held in Stanford, California (host Stanford) at Maples Pavilion.
  Fact 1.145: In that unlabeled row, Stanford (24-6) won the final 3-0 over runner-up Penn State (24-8).
  Fact 1.146: In that unlabeled row, Cal State Northridge and Ohio State are listed as the remaining finishers, with no score.
  Fact 1.147: In 2011, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.148: In 2011, Ohio State (26-6) won the final 3-2 over runner-up UC Santa Barbara (18-15).
  Fact 1.149: In 2011, Penn State and USC are listed as the remaining finishers, with no score.
  Fact 1.150: In 2012, the championship was held in Los Angeles (host USC) at Galen Center.
  Fact 1.151: In 2012, UC Irvine (26-5) won the final 3-0 over runner-up USC (24-6).
  Fact 1.152: In 2012, Lewis and Penn State are listed as the remaining finishers, with no score.
  Fact 1.153: In 2013, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.154: In 2013, UC Irvine (25-7) won the final 3-0 over runner-up BYU (26-5).
  Fact 1.155: In 2013, Loyola Chicago and Penn State are listed as the remaining finishers, with no score.
  Fact 1.156: In 2014, the championship was held in Chicago (host Loyola Chicago) at Gentile Arena.
  Fact 1.157: In 2014, Loyola Chicago (29-1) won the final 3-1 over runner-up Stanford (24-9).
  Fact 1.158: In 2014, BYU and Penn State are listed as third place.
  Fact 1.159: In 2014, Lewis and Erskine are listed as fifth place.
  Fact 1.160: In 2015, the championship was held in Stanford, California (host Stanford) at Maples Pavilion.
  Fact 1.161: In 2015, Loyola Chicago (28-2) won the final 3-2 over runner-up Lewis (27-4).
  Fact 1.162: In 2015, UC Irvine and Penn State are listed as third place.
  Fact 1.163: In 2015, Hawaii and Pfeiffer are listed as fifth place.
  Fact 1.164: In 2016, the championship was held in University Park, Pennsylvania (host Penn State) at Rec Hall.
  Fact 1.165: In 2016, Ohio State (31-2) won the final 3-0 over runner-up BYU (27-4).
  Fact 1.166: In 2016, UCLA and Long Beach State are listed as third place.
  Fact 1.167: In 2016, Erskine and George Mason are listed as fifth place.
  Fact 1.168: In 2017, the championship was held in Columbus, Ohio (host Ohio State) at St. John Arena.
  Fact 1.169: In 2017, Ohio State (32-2) won the final 3-0 over runner-up BYU (26-5).
  Fact 1.170: In 2017, Hawaii and Long Beach State are listed as third place.
  Fact 1.171: In 2017, Barton and Penn State are listed as fifth place.
  Fact 1.172: In 2018, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.
  Fact 1.173: In 2019, the championship was held in Long Beach, California (host Long Beach State) at The Pyramid.
  Fact 1.174: In 2020, the championship was held in Fairfax, Virginia (host George Mason) at EagleBank Arena.
  Fact 1.175: In 2021, the championship was held in Columbus, Ohio (host Ohio State) at Covelli Arena.
  Fact 1.176: In 2022, the championship was held in Los Angeles (host UCLA) at Pauley Pavilion.

Retrieved items:
<item 1>
NCAA Men's National Collegiate Volleyball Championship
The six teams were seeded according to the same methods used to seed the four teams in previous tournaments ; the top two seeds received byes into the Final
Four , while the third seed faced the sixth seed and the fourth seed faced the fifth seed in the quarterfinals . May 5 : Quarterfinals ( # 3 vs. # 6 seed ; # 4
vs. # 5 seed ) May 7 : Semifinals ( # 1 vs. # 4 - # 5 winner ; # 2 vs. # 3 - # 6 winner ) May 9 : NCAA Championship Quarterfinals Tuesday , May 5 , 2015 Maples
Pavilion , Stanford , California Semifinals Thursday , May 7 , 2015 Maples Pavilion , Stanford , California Championship Saturday , May 9 , 2015 Maples Pavilion
, Stanford ,
</item 1>

<item 2>
NCAA Men's National Collegiate Volleyball Championship
California - based universities have dominated the men 's volleyball national championship ; Loyola Chicago , Penn State , Ohio State and BYU are the only
non-California universities to have won the National Collegiate championship ; Hawaii and Lewis also won the championship tournament , but had their victories
vacated due to NCAA rules violations . Only seven non-California universities have participated in the National Collegiate championship match ( Loyola , BYU ,
Penn State , Ohio State , IPFW , Hawaii , and Lewis ) , although other universities such as Princeton and Ball State have participated in the final four . Only
three finals have involved two non-California schools : the 2003 final , when Lewis defeated BYU but had its win vacated ; the 2015 final , in which Loyola
defeated Lewis ; and the 2016 final , when Ohio State defeated BYU . UCLA , Southern California , Penn State , Stanford , and Long Beach State are the only
schools in Division I to have won an NCAA national championship in both men and women 's volleyball .
</item 2>

<item 3>
NCAA Men's National Collegiate Volleyball Championship
Gender Equity -- Boys ' and Mens ' Volleyball Participation Continues to Lag , April 2009 Jump up ^
http://fs.ncaa.org/Docs/stats/m_volleyball_champs_records/2012/d1/2012d1mvbchamp.pdf Jump up ^ UC Irvine defeats BYU in three sets to claim consecutive national
title , NCAA.com , May 5 , 2013 Jump up ^ Loyola repeats as men 's NCAA volleyball national champions , Chicago Tribune , May 10 , 2015 Jump up ^ NCAA Tourney
to have 2 play - in matches starting in 2014 , Off the Block , October 23 , 2013 NCAA Men 's National Collegiate Volleyball Championship Tournaments 1970 1971
1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006
</item 3>

<item 4>
NCAA Men's National Collegiate Volleyball Championship
Champions ( edit ) NCAA Men 's National Collegiate Volleyball Championship Year Site ( Host ) Host Arena Final Third Place Final / Other participants Winner
Score Runner - up Third Place Score Fourth Place 1970 Details Los Angeles ( UCLA ) Pauley Pavilion UCLA ( 24 -- 1 ) 3 -- 0 Long Beach State UC Santa Barbara 2
-- 0 Ball State 1971 Details UCLA ( 29 -- 1 ) 3 -- 2 UC Santa Barbara Ball State 2 -- 0 Springfield 1972 Details Muncie , Indiana ( Ball State ) Irving
Gymnasium UCLA ( 27 -- 7 ) 3 -- 2 San Diego State Ball State 2 -- 0 UC Santa Barbara 1973 Details San Diego ( San Diego State ) Peterson Gym San Diego State (
21 -- 5 ) 3 -- 1 Long Beach State Ball State 2 -- 0 Army Details Santa Barbara ,
</item 4>

<item 5>
NCAA Men's National Collegiate Volleyball Championship
Pennsylvania ( Penn State ) Rec Hall Ohio State ( 26 -- 6 ) 3 -- 2 UC Santa Barbara ( 18 -- 15 ) Penn State and USC 2012 Details Los Angeles ( USC ) Galen
Center UC Irvine ( 26 -- 5 ) 3 -- 0 USC ( 24 -- 6 ) Lewis and Penn State 2013 Details Los Angeles ( UCLA ) Pauley Pavilion UC Irvine ( 25 -- 7 ) 3 -- 0 BYU ( 26
-- 5 ) Loyola Chicago and Penn State 2014 Details Chicago ( Loyola Chicago ) Gentile Arena Loyola Chicago ( 29 - 1 ) 3 - 1 Stanford ( 24 - 9 ) 3rd -- BYU and
Penn State 5th -- Lewis and Erskine 2015 Details Stanford , California ( Stanford ) Maples Pavilion Loyola Chicago ( 28 - 2 ) 3 - 2 Lewis ( 27 - 4 ) 3rd -- UC
Irvine and Penn State 5th -- Hawaii and Pfeiffer 2016 Details University Park ,
</item 5>

<item 6>
NCAA Men's National Collegiate Volleyball Championship
Pennsylvania ( Penn State ) Rec Hall Ohio State ( 31 - 2 ) 3 - 0 BYU ( 27 - 4 ) 3rd -- UCLA and Long Beach State 5th -- Erskine and George Mason 2017 Details
Columbus , Ohio ( Ohio State ) St. John Arena Ohio State ( 32 -- 2 ) 3 - 0 BYU ( 26 - 5 ) 3rd -- Hawaii and Long Beach State 5th -- Barton and Penn State 2018
Details Los Angeles ( UCLA ) Pauley Pavilion 2019 Details Long Beach , California ( Long Beach State ) The Pyramid 2020 Details Fairfax , Virginia ( George
Mason ) EagleBank Arena 2021 Details Columbus , Ohio ( Ohio State ) Covelli Arena 2022 Details Los Angeles ( UCLA ) Pauley Pavilion † Vacated due to NCAA
violations Team titles ( edit ) UCLA Pepperdine USC UC Irvine BYU Penn State Stanford Loyola Ohio State ⇙ Hawaii Lewis Long Beach State San Diego State Schools
with national championships -- 19 championships , -- 5 championships , -- 4 championships , -- 3 championships , -- 2 championships ,
</item 6>

<item 7>
NCAA Men's National Collegiate Volleyball Championship
-- 5 championships , -- 4 championships , -- 3 championships , -- 2 championships , -- 1 championship School # Year won UCLA 19 1970 , 1971 , 1972 , 1974 , 1975
, 1976 , 1979 , 1981 , 1982 , 1983 , 1984 , 1987 , 1989 , 1993 , 1995 , 1996 , 1998 , 2000 , 2006 Pepperdine 5 1978 , 1985 , 1986 , 1992 , 2005 Southern
California 1977 , 1980 , 1988 , 1990 UC Irvine 2007 , 2009 , 2012 , 2013 Ohio State 2011 , 2016 , 2017 BYU 1999 , 2001 , 2004 Penn State 1994 , 2008 Stanford
1997 , 2010 Loyola Chicago 2014 , 2015 Vacated 2002 , 2003 Long Beach State 1991 San Diego State 1973 Past tournaments ( edit ) Historically ,
</item 7>

<item 8>
NCAA Men's National Collegiate Volleyball Championship
Stanford , California Championship Saturday , May 9 , 2015 Maples Pavilion , Stanford , California Lewis ( 3 ) 25 22 25 25 Hawaii ( 1 ) 22 20 25 25 5 Penn State
( 1 ) 20 25 16 20 5 Penn State ( 3 ) 25 25 17 27 Lewis ( 2 ) 25 23 15 27 21 Loyola ( Chicago ) ( 3 ) 21 25 25 25 23 UC Irvine ( 0 ) 22 19 17 Loyola ( Chicago )
( 3 ) 25 33 25 Loyola ( Chicago ) ( 3 ) 25 25 25 6 Pfeiffer ( 0 ) 20 31 15 2016 ( edit ) Main article : 2016 NCAA Men 's National Collegiate Volleyball
Tournament See also ( edit ) NCAA Division III Men 's Volleyball Championship NCAA Women 's Volleyball Championship List of NCAA men 's volleyball schools
Pre-NCAA Intercollegiate Volleyball Champions Notes ( edit ) Jump up ^ Athletic Business ,
</item 8>

<item 9>
NCAA Men's National Collegiate Volleyball Championship
2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 National Collegiate Athletic Association NCAA Awards Hall of Champions
Conferences Division I Institutions Athletic directors Baseball Championship CWS Basketball Men Women Cross Country Men Women Field hockey Championship Football
FBS FCS Golf Men Women Ice hockey Men Women Lacrosse Men Women Rowing Women Soccer Men Women Softball Championship WCWS Swimming & Diving Men Women Tennis Men
Women Track and Field Men 's indoor and outdoor Women 's indoor and outdoor Volleyball Men Women Wrestling Championship Division II Institutions Baseball
Championship Basketball Men Women Cross Country Men Women Field hockey Championship Football Championship Golf Men Women Gymnastics Men Women Ice hockey Men
Lacrosse Men Women Rowing Women Soccer Men Women Softball Championship / WCWS Swimming & Diving Men Women Tennis Men Women Track and Field Men 's indoor and
outdoor Women 's indoor and outdoor Volleyball Women Wrestling Championship Division III Institutions Baseball Championship Basketball Men Women Cross Country
Men Women Field hockey Championship Football Championship Golf Men Women Ice hockey Men Women Lacrosse Men Women Rowing Women Soccer Men Women Softball
</item 9>

<item 10>
NCAA Men's National Collegiate Volleyball Championship
( But for Hawaii 's vacated 2002 title , it would have matched this feat with 3 NCAA and 1 AIAW women 's national championships . ) In addition , Stanford (
1996 -- 97 ) and Penn State ( 2007 -- 08 ) are the only universities whose men and women 's volleyball programs won the national championship in the same
academic year . The 2016 championship tournament took place from May 3 -- 7 at Rec Hall on the campus of Penn State . 2011 ( edit ) May 5 , 2011 -- UC Santa
Barbara def . Southern California , 29 - 27 , 24 - 26 , 25 - 15 , 25 - 18 ; Ohio State def . Penn St. , 25 - 18 , 24 - 26 , 25 - 22 , 25 - 23 May 7 , 2011 --
Ohio State def .
</item 10>
=== END ITEM id=d63fa2b424080524 ===

=== ITEM id=3ebe19aa18972ae3 ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 - 13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
  Fact 0.0: The table lists 17 episodes with first airing on September 13, 1969 and last airing on January 17, 1970.
  Fact 0.1: The table lists 8 episodes with first airing on September 12, 1970 and last airing on October 31, 1970.
  Fact 0.2: The table lists 16 episodes with first airing on September 9, 1978 and last airing on December 23, 1978.

Retrieved items:
<item 1>
List of Scooby-Doo, Where Are You! episodes
24 7 `` Who 's Afraid of the Big Bad Werewolf ? '' Ghost of Silas Long the Werewolf / Sheep Rustler Tell Me , Tell Me October 24 , 1970 ( 1970 - 10 - 24 ) Out
on a camping trip , the gang hears the sounds of a wolf , so they decide to follow wolf - like tracks to the open and empty grave of Silas Long , who was
supposedly a werewolf . They follow his tracks further to an old abandoned sawmill filled with wool , empty barrels , and the werewolf ghost himself . 25 8 ``
Do n't Fool with a Phantom '' Wax Phantom / Roger Steven Pretty Mary Sunlight October 31 , 1970 ( 1970 - 10 - 31 ) While participating in the Johnny Sands Dance
Game Show at the local TV station , the teens encounter a phantom made of wax , who steals a safe full of money and kidnaps the station manager . Is the phantom
a hoax , or the result of a curse from an old station employee seeking revenge for the cancellation of his show ?
</item 1>

<item 2>
List of Scooby-Doo, Where Are You! episodes
banner , as the revival series was cancelled . 35 10 `` The Creepy Creature of Vulture 's Claw '' Mantis Creature / Professor Greer November 11 , 1978 ( 1978 -
11 - 11 ) The gang discovers a humanoid mantis creature roaming around Vulture 's Claw Botanical Gardens . 36 11 `` The Diabolical Disc Demon '' The Phantom /
Ace Decade November 18 , 1978 ( 1978 - 11 - 18 ) The kids discovers the Diabolical Disc Demon . He wants a half - finished song of a missing writer and will
stop at nothing to get it . 37 12 `` Scooby 's Chinese Fortune Kooky Caper '' Moon Monster / Uncle Chin November 25 , 1978 ( 1978 - 11 - 25 ) The gang runs into
The Moon Monster . There are rumors that if you run into his shadow , you will be turned into stone .
</item 2>

<item 3>
List of Scooby-Doo, Where Are You! episodes
`` A Clue for Scooby - Doo '' Ghost of Captain Cutler / Captain Cutler September 27 , 1969 ( 1969 - 09 - 27 ) The kids ' beach party is interrupted by a ghost
in a glowing deep sea - diving suit , who they think is connected with the disappearance of several yachts . The mystery leads the gang to a bay known as `` The
Graveyard of Ships '' where they have a run - in with the ghost . `` Mine Your Own Business '' Miner 49er / Hank October 4 , 1969 ( 1969 - 10 - 04 ) Thanks to
Shaggy reading the map upside down , the sleuths end up in Gold City , an old mining town , haunted by the ghost of a miner from 1849 who is said to wander the
mines looking for the last vein of gold .
</item 3>

<item 4>
List of Scooby-Doo, Where Are You! episodes
21 `` Scooby 's Night with a Frozen Fright '' Caveman / Professor Wayne Seven Days a Week October 3 , 1970 ( 1970 - 10 - 03 ) While out fishing , Shaggy and
Scooby - Doo hook a two - million - year - old caveman frozen in a block of ice , which the gang learns was lost at sea during a violent storm . They take the
caveman to the Oceanland aquarium , but when someone melts the ice block and the caveman goes on the rampage , the gang decides to stick around and investigate
. 22 5 `` Haunted House Hang - Up '' Headless Spectre / Penrod Stillwall , Phantom / Asa Shanks Love the World October 10 , 1970 ( 1970 - 10 - 10 ) The Mystery
Machine overheats in front of an old spooky mansion , and the gang goes to look for help , but finds out that the house is being haunted by the Headless Spectre
, a terrifying phantom with no head . The mystery gets even stranger when they begin to hear knocking sounds and clues leading to a treasure .
</item 4>

<item 5>
List of Scooby-Doo, Where Are You! episodes
Wickles September 13 , 1969 ( 1969 - 09 - 13 ) While walking home from the movies , Shaggy and Scooby - Doo discover a black suit of armor in a pickup truck ,
and the gang deliver it to the local museum . The kids later break into the museum to search for clues , after learning that the archaeologist who was
transporting the suit is missing , and they find that the knight 's armor has come to life . `` Hassle in the Castle '' Phantom of Vasquez / Bluestone the Great
September 20 , 1969 ( 1969 - 09 - 20 ) The gang goes out on a boating expedition , but gets lost in a fog and crashes their boat on the mysterious Haunted Isle
. They decide to venture to the abandoned Vázquez Castle on the island for help , but instead encounter a transparent phantom running loose , who threatens them
to leave the island and never return .
</item 5>

<item 6>
List of Scooby-Doo, Where Are You! episodes
The only way to claim the inheritance is for Scooby , and the other four heirs to stay the night in the Colonel 's mansion -- which they quickly learn is
haunted by two phantom shadows . Note : In `` Scoobynatural , '' a season 13 episode of The CW horror fantasy show Supernatural , protagonists Sam and Dean
Winchester along with the angel Castiel get sucked into this episode of Scooby - Doo by an actual ghost where they team up with the Scooby Gang to solve the
mystery . 17 17 `` That 's Snow Ghost '' Snow Ghost / Mr. Greenway January 17 , 1970 ( 1970 - 01 - 17 ) While on a skiing vacation at Wolf 's End Lodge , the
kids are scared by the ghost of a Yeti , called the Snow Ghost , who is believed to turn anyone he captures into ghosts . In search of clues , the gang
eventually meet a Tibetan hermit who thinks he is responsible for summoning the monster . Season 2 ( 1970 ) ( edit ) No . overall No.
</item 6>

<item 7>
List of Scooby-Doo, Where Are You! episodes
On the way there , they meet the Tar Monster , who frightens the workers away while opening the inner sanctum . 31 6 `` A Highland Fling with a Monstrous Thing
'' The Loch Ness Monster and The Ghost of Finnyan McDuff / Jamie Craigmore October 14 , 1978 ( 1978 - 10 - 14 ) The gang travel to Scotland to visit their
friend Aggie MacDuff , who says people have left her castle in fear after ghost sightings . It seems the ghost plays bagpipes to call on the Loch Ness Monster
to help him scare people away from the castle . 32 7 `` The Creepy Case of Old Iron Face '' Old Iron Face / Mama Mione October 21 , 1978 ( 1978 - 10 - 21 ) As
the gang go water - skiing , they encounter Old Iron Face , a phantom who is supposed to have a hideous face . Later the gang 's guide , Captain Morgan ,
disappears , and they set out for the island to find him .
</item 7>

<item 8>
List of Scooby-Doo, Where Are You! episodes
is a Saturday morning cartoon produced by Hanna - Barbera . Contents ( hide ) 1 Series overview 2 Episodes 2.1 Season 1 ( 1969 -- 70 ) 2.2 Season 2 ( 1970 ) 2.3
Season 3 ( 1978 ) ( Revival ) 3 References Series overview ( edit ) Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 -
13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
Episodes ( edit ) Season 1 ( 1969 -- 70 ) ( edit ) No . overall No. in season Title Villain ( s ) Original air date `` What a Night for a Knight '' Black Knight
/ Mr.
</item 8>

<item 9>
List of Scooby-Doo, Where Are You! episodes
( 2015 -- 18 ) Package shows and programming blocks The Scooby - Doo / Dynomutt Hour ( 1976 -- 77 ) Scooby 's All - Star Laff - A-Lympics / Scooby 's All -
Stars ( 1977 -- 78 ) The Richie Rich / Scooby - Doo Show ( 1980 -- 81 ) The Scooby & Scrappy - Doo / Puppy Hour ( 1982 ) Scary Scooby Funnies ( 1984 -- 85 )
Scooby 's Mystery Funhouse ( 1985 -- 86 ) Television films and specials Hanna - Barbera 's All - Star Comedy Ice Revue ( 1978 ) Scooby Goes Hollywood ( 1979 )
Scooby - Doo Meets the Boo Brothers ( 1987 ) Scooby - Doo and the Ghoul School ( 1988 ) Scooby - Doo ! and the Reluctant Werewolf ( 1988 ) Hanna - Barbera 's
50th : A Yabba Dabba Doo Celebration ( 1989 ) Scooby - Doo !
</item 9>

<item 10>
List of Scooby-Doo, Where Are You! episodes
Shaggy later finds a coin inside his pocket from the exhibit , and when the gang go back to return it , they find the mummy has come to life and turned the
professors to stone , and now he wants Shaggy 's coin . 13 13 `` Which Witch is Which ? '' Witch / Zeb Perkins , Zombie / Zeke Perkins December 6 , 1969 ( 1969
- 12 - 06 ) While lost in a swamp , the gang comes across a zombie who spooks them . In the nearby town of Swamp 's End , they learn that a witch nearby brought
the zombie to life , and the gang investigates . 14 14 `` Spooky Space Kook '' Space Kook / Henry Bascombe December 13 , 1969 ( 1969 - 12 - 13 ) The Mystery
Machine runs out of gas in front of a farmhouse , next to an abandoned airfield , which is haunted by a UFO and its ghostly alien driver . 15 15 `` Go Away
Ghost Ship '' Ghost of Redbeard / C.L.
</item 10>

<item 11>
List of Scooby-Doo, Where Are You! episodes
11 11 `` A Gaggle of Galloping Ghosts '' Count Dracula , Werewolf , Frankenstein 's Monster and the Gypsy / Big Bob Oakley , alias `` The Actor '' November 22 ,
1969 ( 1969 - 11 - 22 ) While on their way to Franken Castle , the gang stop to get their fortunes told by a gypsy . She warns them `` they will meet their doom
'' if they go to the castle . The gang goes to the castle anyway , where they are confronted by Count Dracula , Frankenstein 's monster and a Werewolf . 12 12
`` Scooby - Doo and a Mummy , Too '' Mummy of Ankha / Dr. Najib November 29 , 1969 ( 1969 - 11 - 29 ) While visiting a museum , the gang learn about the legend
of Ankha , a 3000 - year - old mummy . Legend had it that the mummy will come back alive and turn people to stone if he is removed from his tomb .
</item 11>

<item 12>
List of Scooby-Doo, Where Are You! episodes
The Willawaw ! '' The Williwaw and Owl Men / Grey Fox and henchmen September 9 , 1978 ( 1978 - 09 - 09 ) While visiting Velma 's Uncle Dave , the gang find out
he has been kidnapped from his home , and that a mysterious Williwaw is haunting the area . 27 `` A Creepy Tangle in the Bermuda Triangle '' Skeleton Men / Dr.
Grimsley September 16 , 1978 ( 1978 - 09 - 16 ) While on a boat flowing down the Gulf Stream , the gang end up in the Bermuda Triangle and discover an airplane
- snatching flying saucer and a trio of Skeleton Men . 28 `` A Scary Night with a Snow Beast Fright '' Snow Beast / Dr. Bapiste September 23 , 1978 ( 1978 - 09
- 23 ) After being invited by Professor Krueger at the North Pole , the gang finds out that he has been captured . After they meet an Eskimo named Chief Minook
, he gets captured as well , and the gang attempts to solve the mystery .
</item 12>

<item 13>
List of Scooby-Doo, Where Are You! episodes
15 15 `` Go Away Ghost Ship '' Ghost of Redbeard / C.L. Magnus , Ghosts of Redbeard 's Crew / Hired Henchmen December 20 , 1969 ( 1969 - 12 - 20 ) The newspaper
reports that local shipping company owner C.L. Magnus 's company is going out of business , because the ghost of the pirate Redbeard is haunting the harbor and
looting Magnus ' ships . After reading the story and consulting Magnus , the gang sets out to see if they can stop the ghost . 16 16 `` A Night of Fright is No
Delight '' Phantom Shadows ( Giggling Green Ghosts ) / Cosgoode Creeps and Cuthbert Crawls January 10 , 1970 ( 1970 - 01 - 10 ) Scooby - Doo is named in the
will of Colonel Beauregard Sanders , an eccentric millionaire whose life he saved several years earlier .
</item 13>

<item 14>
List of Scooby-Doo, Where Are You! episodes
5 5 `` Decoy for a Dognapper '' Indian Witch Doctor and Ghost of Geronimo / Buck Masters October 11 , 1969 ( 1969 - 10 - 11 ) When a series of local dognappings
alarms prize - winning dog trainer Buck Masters , the gang offers to have Scooby - Doo pose as a decoy to catch the dognappers . However , their plan works too
well as Scooby is himself dognapped , leading the gang to discover that the dognappers appear to be under the command of a ghostly Indian witch doctor . 6 6 ``
What the Hex Going On ? '' Ghost of Elias Kingston / Stuart Weatherby October 18 , 1969 ( 1969 - 10 - 18 ) The kids pay a visit to their friend Sharon Weatherby
, whose Uncle Stuart has been cursed by the ghost of the family 's neighbor , Elias Kingston . When Uncle Stuart disappears altogether , Mystery , Inc. ventures
into the abandoned and allegedly haunted Kingston Mansion next door , in search of him and the ghost .
</item 14>

<item 15>
List of Scooby-Doo, Where Are You! episodes
9 9 `` The Backstage Rage '' Phantom Puppeteer / Mr. Pietro November 8 , 1969 ( 1969 - 11 - 08 ) While getting a pizza , Shaggy and Scooby - Doo come across a
violin case filled with counterfeit money . While Scooby is distracted by a dog puppet , the case of money is stolen away . Shaggy , Scooby , and the rest of
the gang find a string puppet controller at the scene and follow it to the local puppet theater , where they uncover a counterfeiting operation , controlled by
a spooky puppet master . 10 10 `` Bedlam in the Big Top '' Ghost Clown / Harry the Hypnotist November 15 , 1969 ( 1969 - 11 - 15 ) Mystery , Inc. meets a
strongman and a midget , both on the run from a circus allegedly haunted by a ghost clown . The gang goes to the circus grounds to investigate , but several of
them fall victim to the Ghost Clown 's powers of hypnotism .
</item 15>

<item 16>
List of Scooby-Doo, Where Are You! episodes
in Arabian Nights ( 1994 ) Scooby - Doo : Behind the Scenes ( 1998 ) Night of the Living Doo ( 2001 ) Scooby - Doo ! Spooky Games ( 2012 ) Scooby - Doo !
Haunted Holidays ( 2012 ) Scooby - Doo ! and the Spooky Scarecrow ( 2013 ) Scooby - Doo ! Mecha Mutt Menace ( 2013 ) Scooby - Doo ! Ghastly Goals ( 2014 )
Scooby - Doo ! and the Beach Beastie ( 2015 ) Lego Scooby - Doo ! Knight Time Terror ( 2015 ) Direct - to - video films Scooby - Doo on Zombie Island ( 1998 )
Scooby - Doo ! and the Witch 's Ghost ( 1999 ) Scooby - Doo and the Alien Invaders ( 2000 ) Scooby - Doo and the Cyber Chase ( 2001 ) Scooby - Doo ! and the
Legend of the Vampire ( 2003 ) Scooby - Doo !
</item 16>

<item 17>
List of Scooby-Doo, Where Are You! episodes
This is initially the series finale and the last episode under the Scooby - Doo , Where Are You ! name until September , 1978 . Season 3 ( 1978 ) ( revival ) (
edit ) Note : Only the first nine episodes of the sixteen episode 1978 season of Scooby - Doo , listed below , were broadcast under the Scooby - Doo , Where are
You ! name . The revival series was canceled afterward , and the remaining seven episodes , that were intended for the revival , were instead broadcast during
the Scooby 's All - Stars block , and all sixteen were rerun during this block and later syndicated as part of The Scooby - Doo Show . See List of The Scooby -
Doo Show episodes for the entire season run and The Scooby - Doo Show for proper production credits . No . overall No. in season Title Villain ( s ) Original
air date 26 `` Watch Out ! The Willawaw ! ''
</item 17>

<item 18>
List of Scooby-Doo, Where Are You! episodes
Blowout Beach Bash ( 2017 ) Scooby - Doo ! & Batman : The Brave and the Bold ( 2018 ) Live - action films Scooby - Doo ( 2002 ) 2 : Monsters Unleashed ( 2004 )
The Mystery Begins ( 2009 ) Curse of the Lake Monster ( 2010 ) Daphne & Velma ( 2018 ) Video games Scooby - Doo ( 1986 ) Mystery ( 1995 ) Mystery of the Fun
Park Phantom ( 1999 ) Mystery Adventures ( 2000 ) Classic Creep Capers ( 2000 ) The Cyber Chase ( 2001 ) Night of 100 Frights ( 2002 ) Mystery Mayhem ( 2004 )
Unmasked ( 2005 ) Who 's Watching Who ?
</item 18>

<item 19>
List of Scooby-Doo, Where Are You! episodes
( 2012 ) Scooby - Doo ! Mask of the Blue Falcon ( 2013 ) Scooby - Doo ! Adventures : The Mystery Map ( 2013 ) Scooby - Doo ! Stage Fright ( 2013 ) Scooby - Doo
! WrestleMania Mystery ( 2014 ) Scooby - Doo ! Frankencreepy ( 2014 ) Scooby - Doo ! Moon Monster Madness ( 2015 ) Scooby - Doo ! and Kiss : Rock and Roll
Mystery ( 2015 ) Lego Scooby - Doo ! Haunted Hollywood ( 2016 ) Scooby - Doo ! and WWE : Curse of the Speed Demon ( 2016 ) Scooby - Doo ! Shaggy 's Showdown (
2017 ) Lego Scooby - Doo ! Blowout Beach Bash ( 2017 ) Scooby - Doo !
</item 19>

<item 20>
List of Scooby-Doo, Where Are You! episodes
episodes ( 1969 -- 1970 ) The New Scooby - Doo Movies episodes ( 1972 -- 73 ) The Scooby - Doo Show episodes ( 1976 -- 78 ) Scooby - Doo and Scrappy - Doo (
1979 -- 1980 ) Scooby - Doo and Scrappy - Doo ( 1980 -- 82 ) The New Scooby and Scrappy - Doo Show / The New Scooby - Doo Mysteries ( 1983 -- 84 ) The 13 Ghosts
of Scooby - Doo ( 1985 ) A Pup Named Scooby - Doo episodes ( 1988 -- 1991 ) What 's New , Scooby - Doo ? episodes ( 2002 -- 06 ) Shaggy & Scooby - Doo Get a
Clue ! episodes ( 2006 -- 08 ) Scooby - Doo ! Mystery Incorporated episodes ( 2010 -- 13 ) Be Cool , Scooby - Doo !
</item 20>
=== END ITEM id=3ebe19aa18972ae3 ===

=== ITEM id=9f53d3faaacfbc80 ===
Gold sentences and facts:
Sentence 0: During the 1995 -- 96 season , Alan Shearer became the first player to score 100 Premier League goals , and holds the record for the fewest games taken to reach 100 , doing so in 124 appearances . He also holds the record for most goals scored in the Premier League . After Shearer , Harry Kane is the second - fastest to 100 goals , doing so in 141 games .
  Fact 0.0: During the 1995-96 season, Alan Shearer became the first player to score 100 Premier League goals.
  Fact 0.1: Alan Shearer holds the record for the fewest games taken to reach 100 goals.
  Fact 0.2: Alan Shearer reached 100 goals in 124 appearances.
  Fact 0.3: Alan Shearer holds the record for most goals scored in the Premier League.
  Fact 0.4: Harry Kane is the second-fastest player to reach 100 goals.
  Fact 0.5: Harry Kane reached 100 goals in 141 games.
Sentence 1: List of Premier League players with 100 or more goals Rank Player Position Premier League club ( s ) Goals Played Ratio Shearer , Alan Alan Shearer Blackburn Rovers , Newcastle United 260 441 0.59 Rooney , Wayne Wayne Rooney Everton , Manchester United 208 484 0.43 Cole , Andy Andy Cole Newcastle United , Manchester United , Blackburn Rovers , Fulham , Manchester City , Portsmouth 187 414 0.45 Lampard , Frank Frank Lampard MF West Ham United , Chelsea , Manchester City 177 609 0.29 Henry , Thierry Thierry Henry Arsenal 175 258 0.68 6 Fowler , Robbie Robbie Fowler Liverpool , Leeds United , Manchester City 163 379 0.43 7 Defoe , Jermain Jermain Defoe West Ham United , Portsmouth , Tottenham Hotspur , Sunderland , Bournemouth 162 485 0.33 8 Owen , Michael Michael Owen Liverpool , Newcastle United , Manchester United , Stoke City 150 326 0.46 9 Ferdinand , Les Les Ferdinand Queens Park Rangers , Newcastle United , Tottenham Hotspur , West Ham United , Leicester City , Bolton Wanderers 149 351 0.42 10 Sheringham , Teddy Teddy Sheringham Nottingham Forest , Tottenham Hotspur , Manchester United , Portsmouth , West Ham United 146 418 0.35 11 van Persie , Robin Robin van Persie Arsenal , Manchester United 144 280 0.51 12 Agüero , Sergio Sergio Agüero Manchester City 143 204 0.70 13 Hasselbaink , Jimmy Floyd Jimmy Floyd Hasselbaink Leeds United , Chelsea , Middlesbrough , Charlton Athletic 127 288 0.44 14 Keane , Robbie Robbie Keane Coventry City , Leeds United , Tottenham Hotspur , Liverpool , West Ham United , Aston Villa 126 349 0.36 15 Anelka , Nicolas Nicolas Anelka Arsenal , Liverpool , Manchester City , Bolton Wanderers , Chelsea , West Bromwich Albion 125 364 0.34 16 Yorke , Dwight Dwight Yorke Aston Villa , Manchester United , Blackburn Rovers , Birmingham City , Sunderland 123 375 0.33 17 Gerrard , Steven Steven Gerrard MF Liverpool 120 504 0.24 18 Wright , Ian Ian Wright Arsenal , West Ham United 113 213 0.53 19 Dublin , Dion Dion Dublin Manchester United , Coventry City , Aston Villa 111 312 0.36 20 Heskey , Emile Emile Heskey Leicester City , Liverpool , Birmingham City , Wigan Athletic , Aston Villa 110 516 0.21 21 Giggs , Ryan Ryan Giggs MF Manchester United 109 632 0.17 22 Crouch , Peter Peter Crouch Aston Villa , Southampton , Liverpool , Portsmouth , Tottenham Hotspur , Stoke City 107 454 0.23 22 Scholes , Paul Paul Scholes MF Manchester United 107 499 0.21 24 Bent , Darren Darren Bent Ipswich Town , Charlton Athletic , Tottenham Hotspur , Sunderland , Aston Villa , Fulham 106 276 0.38 25 Kane , Harry Harry Kane Tottenham Hotspur , Norwich City 104 149 0.70 26 Drogba , Didier Didier Drogba Chelsea 104 254 0.41 27 Lukaku , Romelu Romelu Lukaku West Bromwich Albion , Everton , Manchester United 101 216 0.47 28 Le Tissier , Matt Matt Le Tissier MF Southampton 100 270 0.37 Italics show players still playing professional football ; Bold shows players still playing in the Premier League .
  Fact 1.0: The list is of Premier League players with 100 or more goals.
  Fact 1.1: The table columns are rank, player, position, Premier League club(s), goals, games played, and ratio.
  Fact 1.2: Alan Shearer played for Blackburn Rovers and Newcastle United, scoring 260 goals in 441 games (ratio 0.59).
  Fact 1.3: Wayne Rooney played for Everton and Manchester United, scoring 208 goals in 484 games (ratio 0.43).
  Fact 1.4: Andy Cole played for Newcastle United, Manchester United, Blackburn Rovers, Fulham, Manchester City and Portsmouth, scoring 187 goals in 414 games (ratio 0.45).
  Fact 1.5: Frank Lampard (position MF) played for West Ham United, Chelsea and Manchester City, scoring 177 goals in 609 games (ratio 0.29).
  Fact 1.6: Thierry Henry played for Arsenal, scoring 175 goals in 258 games (ratio 0.68).
  Fact 1.7: Rank 6: Robbie Fowler played for Liverpool, Leeds United and Manchester City, scoring 163 goals in 379 games (ratio 0.43).
  Fact 1.8: Rank 7: Jermain Defoe played for West Ham United, Portsmouth, Tottenham Hotspur, Sunderland and Bournemouth, scoring 162 goals in 485 games (ratio 0.33).
  Fact 1.9: Rank 8: Michael Owen played for Liverpool, Newcastle United, Manchester United and Stoke City, scoring 150 goals in 326 games (ratio 0.46).
  Fact 1.10: Rank 9: Les Ferdinand played for Queens Park Rangers, Newcastle United, Tottenham Hotspur, West Ham United, Leicester City and Bolton Wanderers, scoring 149 goals in 351 games (ratio 0.42).
  Fact 1.11: Rank 10: Teddy Sheringham played for Nottingham Forest, Tottenham Hotspur, Manchester United, Portsmouth and West Ham United, scoring 146 goals in 418 games (ratio 0.35).
  Fact 1.12: Rank 11: Robin van Persie played for Arsenal and Manchester United, scoring 144 goals in 280 games (ratio 0.51).
  Fact 1.13: Rank 12: Sergio Aguero played for Manchester City, scoring 143 goals in 204 games (ratio 0.70).
  Fact 1.14: Rank 13: Jimmy Floyd Hasselbaink played for Leeds United, Chelsea, Middlesbrough and Charlton Athletic, scoring 127 goals in 288 games (ratio 0.44).
  Fact 1.15: Rank 14: Robbie Keane played for Coventry City, Leeds United, Tottenham Hotspur, Liverpool, West Ham United and Aston Villa, scoring 126 goals in 349 games (ratio 0.36).
  Fact 1.16: Rank 15: Nicolas Anelka played for Arsenal, Liverpool, Manchester City, Bolton Wanderers, Chelsea and West Bromwich Albion, scoring 125 goals in 364 games (ratio 0.34).
  Fact 1.17: Rank 16: Dwight Yorke played for Aston Villa, Manchester United, Blackburn Rovers, Birmingham City and Sunderland, scoring 123 goals in 375 games (ratio 0.33).
  Fact 1.18: Rank 17: Steven Gerrard (position MF) played for Liverpool, scoring 120 goals in 504 games (ratio 0.24).
  Fact 1.19: Rank 18: Ian Wright played for Arsenal and West Ham United, scoring 113 goals in 213 games (ratio 0.53).
  Fact 1.20: Rank 19: Dion Dublin played for Manchester United, Coventry City and Aston Villa, scoring 111 goals in 312 games (ratio 0.36).
  Fact 1.21: Rank 20: Emile Heskey played for Leicester City, Liverpool, Birmingham City, Wigan Athletic and Aston Villa, scoring 110 goals in 516 games (ratio 0.21).
  Fact 1.22: Rank 21: Ryan Giggs (position MF) played for Manchester United, scoring 109 goals in 632 games (ratio 0.17).
  Fact 1.23: Rank 22: Peter Crouch played for Aston Villa, Southampton, Liverpool, Portsmouth, Tottenham Hotspur and Stoke City, scoring 107 goals in 454 games (ratio 0.23).
  Fact 1.24: Rank 22: Paul Scholes (position MF) played for Manchester United, scoring 107 goals in 499 games (ratio 0.21).
  Fact 1.25: Rank 24: Darren Bent played for Ipswich Town, Charlton Athletic, Tottenham Hotspur, Sunderland, Aston Villa and Fulham, scoring 106 goals in 276 games (ratio 0.38).
  Fact 1.26: Rank 25: Harry Kane played for Tottenham Hotspur and Norwich City, scoring 104 goals in 149 games (ratio 0.70).
  Fact 1.27: Rank 26: Didier Drogba played for Chelsea, scoring 104 goals in 254 games (ratio 0.41).
  Fact 1.28: Rank 27: Romelu Lukaku played for West Bromwich Albion, Everton and Manchester United, scoring 101 goals in 216 games (ratio 0.47).
  Fact 1.29: Rank 28: Matt Le Tissier (position MF) played for Southampton, scoring 100 goals in 270 games (ratio 0.37).
  Fact 1.30: Italics mark players still playing professional football.
  Fact 1.31: Bold marks players still playing in the Premier League.

Retrieved items:
<item 1>
Manchester United F.C.
Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City Blackburn Rovers Blackpool
Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Norwich City
Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town Wigan Athletic Wimbledon (
defunct ) Wolverhampton Wanderers ( returning in 2018 - 19 ) Competition Teams winners Players foreign foreign scorers winners Managers Stadia Founding
Broadcasting foundation Broadcasters Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot Golden Glove Manager of the
Season Player of the Season Manager of the Month Player of the Month Goal of the Month Players with 500 + appearances Players with 100 + goals Top scorers by
season Goalkeepers with 100 + clean sheets 10 Seasons Awards 20 Seasons Awards Finances Richest clubs : Deloitte list Forbes ' list Team owners Transfer records
Game 39 Premier League -- Football League gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA Champions League UEFA Europa League
Premier League 2 U18 Premier League Premier
</item 1>

<item 2>
List of owners of English football clubs
List of owners of English football clubs - wikipedia List of owners of English football clubs Jump to : navigation , search This is a list of the current owners
of English football clubs , as well as ( in some cases ) their estimated net worth and source of wealth . All figures are listed in millions rather than
billions . For example , £ 1,000 m would be one billion ( 1,000,000,000 ) pounds . Only shareholders with a significant interest ( above 10 % ) are listed .
Contents ( hide ) 1 Premier League 2 Football League Championship 3 League One 4 League Two 5 References Premier League ( edit ) This list is incomplete ; you
can help by expanding it . Club Owner ( s ) Estimated combined net worth Source of wealth Arsenal ( more information ) E. Stanley Kroenke ( 67.05 % ) Alisher
Usmanov ( 30.04 % ) 15 !
</item 2>

<item 3>
Manchester United F.C.
With 33 titles between them ( 20 for Manchester United , 13 for Arsenal ) this fixture has become known as one of the finest Premier League match - ups in
history . Global brand Aeroflot is an official carrier of the club . Manchester United has been described as a global brand ; a 2011 report by Brand Finance ,
valued the club 's trademarks and associated intellectual property at £ 412 million -- an increase of £ 39 million on the previous year , valuing it at £ 11
million more than the second best brand , Real Madrid -- and gave the brand a strength rating of AAA ( Extremely Strong ) . In July 2012 , Manchester United was
ranked first by Forbes magazine in its list of the ten most valuable sports team brands , valuing the Manchester United brand at $2.23 billion . The club is
ranked third in the Deloitte Football Money League ( behind Real Madrid and Barcelona ) . In January 2013 , the club became the first sports team in the world
to be valued at $3 billion . Forbes Magazine valued the club at $3.3 billion -- $1.2 billion higher than the next most valuable sports team .
</item 3>

<item 4>
List of Premier League players with 100 or more goals
Newcastle United Southampton Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City
Blackburn Rovers Blackpool Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United
Middlesbrough Norwich City Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town
Wigan Athletic Wimbledon ( defunct ) Wolverhampton Wanderers ( returning in 2018 - 19 ) Competition Teams winners Players foreign foreign scorers winners
Managers Stadia Founding Broadcasting foundation Broadcasters Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot
Golden Glove Manager of the Season Player of the Season Manager of the Month Player of the Month Goal of the Month Players with 500 + appearances Players with
100 + goals Top scorers by season Goalkeepers with 100 + clean sheets 10 Seasons Awards 20 Seasons Awards Finances Richest clubs : Deloitte list Forbes ' list
Team owners Transfer records Game 39 Premier League -- Football League gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA
Champions League UEFA Europa League
</item 4>

<item 5>
List of Premier League players with 100 or more goals
PremierLeague.com . Premier League . Retrieved 10 December 2017 . Premier League Seasons 1992 -- 93 1993 -- 94 1994 -- 95 1995 -- 96 1996 -- 97 1997 -- 98 1998
-- 99 1999 -- 2000 2000 -- 01 2001 -- 02 2002 -- 03 2003 -- 04 2004 -- 05 2005 -- 06 2006 -- 07 2007 -- 08 2008 -- 09 2009 -- 10 2010 -- 11 2011 -- 12 2012 --
13 2013 -- 14 2014 -- 15 2015 -- 16 2016 -- 17 2017 -- 18 2018 -- 19 Clubs 2017 -- 18 AFC Bournemouth Arsenal Brighton & Hove Albion Burnley Chelsea Crystal
Palace Everton Huddersfield Town Leicester City Liverpool Manchester City Manchester United Newcastle United Southampton Stoke City Swansea City Tottenham
Hotspur Watford West Bromwich Albion West Ham
</item 5>

<item 6>
List of Premier League players with 100 or more goals
List of Premier League players with 100 or more goals - wikipedia List of Premier League players with 100 or more goals This is the latest accepted revision ,
reviewed on 19 April 2018 . Jump to : navigation , search See also : List of footballers in England and Scotland by number of league goals Alan Shearer was the
first player to score 200 Premier League goals , and only player to score 100 goals for two clubs . Wayne Rooney is the second Premier League player to score
200 goals or more , behind only Shearer and the only active player as of 2018 to do so . Frank Lampard is the Premier League 's highest scoring midfielder of
all time . Thierry Henry scored 175 Premier League goals , the most by a foreign player . Ryan Giggs is the only player to have scored in each of the first 21
Premier League seasons . Didier Drogba is the only African player to score 100 Premier League goals . Since the Premier League 's formation at the start of the
1992 -- 93 season , 28 players have managed to accrue 100 or more goals in the competition .
</item 6>

<item 7>
Reading F.C.
-- 09 2009 -- 10 2010 -- 11 2011 -- 12 2012 -- 13 2013 -- 14 2014 -- 15 2015 -- 16 2016 -- 17 2017 -- 18 Clubs 2017 -- 18 AFC Bournemouth Arsenal Brighton &
Hove Albion Burnley Chelsea Crystal Palace Everton Huddersfield Town Leicester City Liverpool Manchester City Manchester United Newcastle United Southampton
Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City Blackburn Rovers Blackpool
Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Norwich City
Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town Wigan Athletic Wimbledon
Wolverhampton Wanderers Competition Teams winners Players foreign foreign scorers winners Managers current Stadia Founding Broadcasting foundation Broadcasters
Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot Golden Glove Manager of the Season Player of the Season Manager
of the Month Player of the Month Goal of the Month Players with 500 + appearances
</item 7>

<item 8>
Graph query row:
player: Wayne Rooney
relationship: RELATED_TO
related_entity: Alan Shearer
fact: Wayne Rooney was behind only Alan Shearer in Premier League goals of 200 or more
context: None
result: None
outcome: None
date: None
score: None
</item 8>

<item 9>
List of Premier League players with 100 or more goals
During the 1995 -- 96 season , Alan Shearer became the first player to score 100 Premier League goals , and holds the record for the fewest games taken to reach
100 , doing so in 124 appearances . He also holds the record for most goals scored in the Premier League . After Shearer , Harry Kane is the second - fastest to
100 goals , doing so in 141 games . Players ( edit ) As of 18 April 2018 . Sources : List of Premier League players with 100 or more goals Rank Player Position
Premier League club ( s ) Goals Played Ratio Shearer , Alan Alan Shearer Blackburn Rovers , Newcastle United 260 441 0.59 Rooney , Wayne Wayne Rooney Everton ,
Manchester United 208 484 0.43 Cole , Andy Andy Cole Newcastle United , Manchester United , Blackburn Rovers , Fulham , Manchester City , Portsmouth 187 414
0.45 Lampard , Frank Frank Lampard MF West Ham United , Chelsea , Manchester City 177 609 0.29 Henry , Thierry Thierry Henry Arsenal 175 258 0.68 6 Fowler ,
Robbie Robbie Fowler Liverpool ,
</item 9>

<item 10>
List of Premier League players with 100 or more goals
Bold shows players still playing in the Premier League . See also ( edit ) English football first tier top scorers List of top Premier League goal scorers by
season List of Premier League players with 500 or more appearances References ( edit ) Jump up ^ `` Bent poised to join 100 club '' . PremierLeague.com .
Premier League . 30 January 2012 . Archived from the original on 20 October 2013 . Retrieved 2 February 2012 . Jump up ^ `` Bent delighted to join 100 goals
club '' . PremierLeague.com . Premier League . 2 February 2012 . Retrieved 2 February 2012 . Jump up ^ Dan Kilpatrick ( 4 February 2018 ) . `` Tottenham striker
Harry Kane scores 100th Premier League goal '' . ESPN . ^ Jump up to : `` Premier League Player Stats : Goals '' . PremierLeague.com . Premier League .
Retrieved 10 December 2017 . Jump up ^ `` Premier League Players -- Overview and Stats '' . PremierLeague.com . Premier League .
</item 10>

<item 11>
Reading F.C.
the Season Manager of the Month Player of the Month Goal of the Month Players with 500 + appearances Players with 100 + goals Top scorers by season Goalkeepers
with 100 + clean sheets 10 Seasons Awards 20 Seasons Awards Finances Richest clubs : Deloitte list Forbes ' list Team owners Transfer records Game 39 Premier
League -- Football League gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA Champions League UEFA Europa League Premier League 2
U18 Premier League Premier League International Cup Retrieved from `` https://en.wikipedia.org/w/index.php?title=Reading_F.C.&oldid=819311942 '' Categories :
Reading F.C. Association football clubs established in 1871 Sport in Reading , Berkshire Premier League clubs English Football League clubs Southern Football
League clubs 1871 establishments in England Football clubs in Berkshire Football clubs in England Hidden categories : Webarchive template wayback links Articles
containing Thai - language text CS1 errors : external links Wikipedia indefinitely move - protected pages Use British English from January 2013 Use dmy dates
from December 2014 Pages using deprecated image syntax Pages using Template : Football kit with incorrect pattern parameters Articles with hAudio microformats
Articles including recorded
</item 11>

<item 12>
Reading F.C.
Reading have lost the two highest - scoring matches in the history of the Premier League ; Portsmouth 7 -- 4 Reading on 29 September 2007 , and Tottenham
Hotspur 6 -- 4 Reading on 29 December 2007 , as well as losing the highest - scoring League Cup game , Reading 5 -- 7 Arsenal on 30 October 2012 . The player
with the most league appearances is Martin Hicks , with 500 from 1978 to 1991 . The most capped player is Kevin Doyle , who earned 26 for the Republic of
Ireland whilst at the club . The most league goals in total and in a season are held by Ronnie Blackman with 158 from 1947 to 1954 and 39 in 1951 -- 52
respectively . The player with the most league goals in a game is Arthur Bacon with six against Stoke City in 1930 -- 31 . The first Reading - based player to
play in the FIFA World Cup was Bobby Convey in 2006 with the United States .
</item 12>

<item 13>
List of Premier League players with 100 or more goals
Charlton Athletic 127 288 0.44 14 Keane , Robbie Robbie Keane Coventry City , Leeds United , Tottenham Hotspur , Liverpool , West Ham United , Aston Villa 126
349 0.36 15 Anelka , Nicolas Nicolas Anelka Arsenal , Liverpool , Manchester City , Bolton Wanderers , Chelsea , West Bromwich Albion 125 364 0.34 16 Yorke ,
Dwight Dwight Yorke Aston Villa , Manchester United , Blackburn Rovers , Birmingham City , Sunderland 123 375 0.33 17 Gerrard , Steven Steven Gerrard MF
Liverpool 120 504 0.24 18 Wright , Ian Ian Wright Arsenal , West Ham United 113 213 0.53 19 Dublin , Dion Dion Dublin Manchester United , Coventry City , Aston
Villa 111 312 0.36 20 Heskey , Emile Emile Heskey Leicester City , Liverpool , Birmingham City , Wigan Athletic , Aston Villa 110 516 0.21 21 Giggs , Ryan Ryan
Giggs MF Manchester United 109 632 0.17 22 Crouch ,
</item 13>

<item 14>
Manchester United F.C.
2009 and 2011 Manchester United are one of the most successful clubs in Europe . The club 's first trophy was the Manchester Cup , which it won as Newton Heath
LYR in 1886 . In 1908 , the club won its first league title , and won the FA Cup for the first time the following year . Manchester United won the most trophies
in the 1990s ; five league titles , four FA Cups , one League Cup , five Charity Shields ( one shared ) , one UEFA Champions League , one UEFA Cup Winners ' Cup
, one UEFA Super Cup and one Intercontinental Cup . The club holds the record for most top - division titles ( 20 ) -- including a record 13 Premier League
titles -- and FA Community Shields ( 21 ) . It was also the first English club to win the European Cup in 1968 , and , as of 2017 , is the only British club to
have won the Club World Cup , in 2008 . United also became the sole British club to win the Intercontinental Cup , in 1999 .
</item 14>

<item 15>
Manchester United F.C.
The 1958 Munich air disaster claimed the lives of eight players . In 1968 , under the management of Matt Busby , Manchester United became the first English
football club to win the European Cup . Alex Ferguson won 38 trophies as manager , including 13 Premier League titles , 5 FA Cups and 2 UEFA Champions Leagues ,
between 1986 and 2013 , when he announced his retirement . José Mourinho is the club 's current manager , having been appointed on 27 May 2016 . Manchester
United was the highest - earning football club in the world for 2016 -- 17 , with an annual revenue of € 676.3 million , and the world 's most valuable football
club in 2017 , valued at £ 2.86 billion . As of June 2015 , it is the world 's most valuable football brand , estimated to be worth $1.2 billion .
</item 15>

<item 16>
Manchester United F.C.
The club 's focus on commercial and sporting success brought significant profits in an industry often characterised by chronic losses . The strength of the
Manchester United brand was bolstered by intense off - the - field media attention to individual players , most notably David Beckham ( who quickly developed
his own global brand ) . This attention often generates greater interest in on - the - field activities , and hence generates sponsorship opportunities -- the
value of which is driven by television exposure . During his time with the club , Beckham 's popularity across Asia was integral to the club 's commercial
success in that part of the world . Because higher league placement results in a greater share of television rights , success on the field generates greater
income for the club . Since the inception of the Premier League , Manchester United has received the largest share of the revenue generated from the BSkyB
broadcasting deal . Manchester United has also consistently enjoyed the highest commercial income of any English club ; in 2005 -- 06 , the club 's commercial
arm generated £ 51 million , compared to £ 42.5 million at Chelsea , £ 39.3 million at Liverpool , £ 34 million at Arsenal and £ 27.9 million at Newcastle
United .
</item 16>

<item 17>
List of Premier League players with 100 or more goals
gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA Champions League UEFA Europa League Premier League 2 U18 Premier League Premier
League International Cup Retrieved from `` https://en.wikipedia.org/w/index.php?title=List_of_Premier_League_players_with_100_or_more_goals&oldid=837185393 ''
Categories : Lists of Premier League players Association football records and statistics Hidden categories : Wikipedia pending changes protected pages Use dmy
dates from March 2012 Articles with hCards Talk About Wikipedia Bosanski Dansk Español Italiano Shqip Українська Edit links This page was last edited on 19
April 2018 , at 07 : 24 . About Wikipedia
</item 17>

<item 18>
Reading F.C.
Brentford Bristol City Burton Albion Cardiff City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Millwall Norwich City Nottingham Forest
Preston North End Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Wolverhampton Wanderers Former clubs AFC Bournemouth Blackburn
Rovers Blackpool Brighton & Hove Albion Burnley Charlton Athletic Colchester United Coventry City Crewe Alexandra Crystal Palace Doncaster Rovers Gillingham
Huddersfield Town Leicester City Luton Town Milton Keynes Dons Newcastle United Oldham Athletic Peterborough United Plymouth Argyle Portsmouth Rotherham United
Scunthorpe United Southampton Southend United Stoke City Swansea City Swindon Town Watford West Bromwich Albion West Ham United Wigan Athletic Yeovil Town
Competition Seasons Teams ( winners ) Players ( foreign ) ( International Caps ) Managers ( current ) Stadia Referees Statistics and awards Record EFL Awards
Golden Boot Golden Glove Manager of the Month Player of the Month Hat - tricks Young Player of the Month Finances Club Owners Premier League -- Football League
gulf Sponsors Coca - Cola ( 2004 -- 10 ) Npower ( 2010 -- 13 ) Sky Bet ( 2013 -- 18 ) Associated competitions
</item 18>

<item 19>
List of Premier League players with 100 or more goals
68 6 Fowler , Robbie Robbie Fowler Liverpool , Leeds United , Manchester City 163 379 0.43 7 Defoe , Jermain Jermain Defoe West Ham United , Portsmouth ,
Tottenham Hotspur , Sunderland , Bournemouth 162 485 0.33 8 Owen , Michael Michael Owen Liverpool , Newcastle United , Manchester United , Stoke City 150 326
0.46 9 Ferdinand , Les Les Ferdinand Queens Park Rangers , Newcastle United , Tottenham Hotspur , West Ham United , Leicester City , Bolton Wanderers 149 351
0.42 10 Sheringham , Teddy Teddy Sheringham Nottingham Forest , Tottenham Hotspur , Manchester United , Portsmouth , West Ham United 146 418 0.35 11 van Persie
, Robin Robin van Persie Arsenal , Manchester United 144 280 0.51 12 Agüero , Sergio Sergio Agüero Manchester City 143 204 0.70 13 Hasselbaink , Jimmy Floyd
Jimmy Floyd Hasselbaink Leeds United , Chelsea , Middlesbrough , Charlton Athletic 127 288 0.44 14 Keane ,
</item 19>

<item 20>
List of Premier League players with 100 or more goals
Ryan Ryan Giggs MF Manchester United 109 632 0.17 22 Crouch , Peter Peter Crouch Aston Villa , Southampton , Liverpool , Portsmouth , Tottenham Hotspur , Stoke
City 107 454 0.23 22 Scholes , Paul Paul Scholes MF Manchester United 107 499 0.21 24 Bent , Darren Darren Bent Ipswich Town , Charlton Athletic , Tottenham
Hotspur , Sunderland , Aston Villa , Fulham 106 276 0.38 25 Kane , Harry Harry Kane Tottenham Hotspur , Norwich City 104 149 0.70 26 Drogba , Didier Didier
Drogba Chelsea 104 254 0.41 27 Lukaku , Romelu Romelu Lukaku West Bromwich Albion , Everton , Manchester United 101 216 0.47 28 Le Tissier , Matt Matt Le
Tissier MF Southampton 100 270 0.37 Italics show players still playing professional football ; Bold shows players still playing in the Premier League .
</item 20>
=== END ITEM id=9f53d3faaacfbc80 ===
