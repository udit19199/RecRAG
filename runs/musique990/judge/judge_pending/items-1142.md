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

=== ITEM id=c70756bcc4384ea1 ===
Gold sentences and facts:
Sentence 0: The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
  Fact 0.0: The Martin Marietta Corporation was an American company.
  Fact 0.1: The Martin Marietta Corporation was founded in 1961.
  Fact 0.2: The Martin Marietta Corporation was founded through the merger of the Glenn L. Martin Company and American Marietta Corporation.
  Fact 0.3: The combined Martin Marietta company became a leader in chemicals, aerospace, and electronics.
  Fact 0.4: In 1995, Martin Marietta merged with Lockheed Corporation to form Lockheed Martin.
Sentence 1: The ASM-N-5 Gorgon V was an unpowered air-to-surface missile, developed by the Glenn L. Martin Company during the early 1950s for use by the United States Navy as a chemical weapon delivery vehicle. Developed from the earlier PTV-N-2 Gorgon IV test vehicle, the program was cancelled without any Gorgon Vs seeing service.
  Fact 1.0: The ASM-N-5 Gorgon V was an unpowered air-to-surface missile.
  Fact 1.1: The ASM-N-5 Gorgon V was developed by the Glenn L. Martin Company during the early 1950s.
  Fact 1.2: The ASM-N-5 Gorgon V was developed for use by the United States Navy as a chemical weapon delivery vehicle.
  Fact 1.3: The ASM-N-5 Gorgon V was developed from the earlier PTV-N-2 Gorgon IV test vehicle.
  Fact 1.4: The Gorgon V program was cancelled.
  Fact 1.5: No Gorgon Vs saw service.

Retrieved items:
<item 1>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 1>

<item 2>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 2>

<item 3>
ASM-N-5 Gorgon V
The ASM-N-5 Gorgon V was an unpowered air-to-surface missile, developed by the Glenn L. Martin Company during the early 1950s for use by the United States Navy
as a chemical weapon delivery vehicle. Developed from the earlier PTV-N-2 Gorgon IV test vehicle, the program was cancelled without any Gorgon Vs seeing
service.
</item 3>

<item 4>
Aerotech Consumer Aerospace
The company's headquarters are located in Cedar City, Utah and its products are sold mainly through US and international dealers. They specialize in APCP mid
and high power rocket motors, as well as supplying rocket kits designed around their motors.
</item 4>

<item 5>
Orano Cycle
Orano Cycle, formerly COGEMA ("Compagnie générale des matières nucléaires") and Areva NC, is a French nuclear company. It is the main subsidiary of Orano S.A.
The company was created in 1976 from the production division of the French government's CEA (English: "Atomic Energy Commission"). It is an industrial group
active in all stages of the uranium fuel cycle, including uranium mining, conversion, enrichment, spent fuel reprocessing, and recycling. In 2001, COGEMA was
merged with Framatome and CEA Industrie to form the larger group Areva; the subsidiary's name was changed to "Areva NC" in March 2006. In 2018, it changed its
name to Orano Cycle to reflect the restructuring of Areva.
</item 5>

<item 6>
Aerojet
Aerojet was an American rocket and missile propulsion manufacturer based primarily in Rancho Cordova, California, with divisions in Redmond, Washington, Orange
and Gainesville in Virginia, and Camden, Arkansas. Aerojet was owned by GenCorp. In 2013, Aerojet was merged by GenCorp with the former Pratt & Whitney
Rocketdyne to form Aerojet Rocketdyne.
</item 6>

<item 7>
GAM-63 RASCAL
The GAM-63 RASCAL was a supersonic air-to-surface missile that was developed by the Bell Aircraft Company. The RASCAL was the United States Air Force's first
nuclear armed standoff missile. The RASCAL was initially designated the ASM-A-2, then re-designated the B-63 in 1951 and finally re-designated the GAM-63 in
1955. The name RASCAL was the acronym for RAdar SCAnning Link, the missile's guidance system. The RASCAL project was cancelled in September 1958.
</item 7>

<item 8>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 8>

<item 9>
Northrop Corporation
Northrop Corporation was a leading United States aircraft manufacturer from its formation in 1939 until its 1994 merger with Grumman to form Northrop Grumman.
The company is known for its development of the flying wing design, most successfully the B-2 Spirit stealth bomber.
</item 9>

<item 10>
General Electric
GE's history of working with turbines in the power-generation field gave them the engineering know-how to move into the new field of aircraft
turbosuperchargers.[citation needed] Led by Sanford Alexander Moss, GE introduced the first superchargers during World War I, and continued to develop them
during the Interwar period. Superchargers became indispensable in the years immediately prior to World War II, and GE was the world leader in exhaust-driven
supercharging when the war started. This experience, in turn, made GE a natural selection to develop the Whittle W.1 jet engine that was demonstrated in the
United States in 1941. GE ranked ninth among United States corporations in the value of wartime production contracts. Although their early work with Whittle's
designs was later handed to Allison Engine Company, GE Aviation emerged as one of the world's largest engine manufacturers, second only to the British company,
Rolls-Royce plc.
</item 10>
=== END ITEM id=c70756bcc4384ea1 ===

=== ITEM id=8498c8ec3fc54ec6 ===
Gold sentences and facts:
Sentence 0: Jenna - Louise Coleman (born 27 April 1986), professionally known as Jenna Coleman, is an English actress and model. Notable for her work in British television, she is best known for her roles as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009), Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012 -- 2015, 2017) and Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
  Fact 0.0: Jenna-Louise Coleman was born 27 April 1986.
  Fact 0.1: Jenna-Louise Coleman is professionally known as Jenna Coleman.
  Fact 0.2: Jenna Coleman is an English actress and model.
  Fact 0.3: Jenna Coleman is notable for her work in British television.
  Fact 0.4: Jenna Coleman is best known for her role as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009).
  Fact 0.5: Jenna Coleman is best known for her role as Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012 -- 2015, 2017).
  Fact 0.6: Jenna Coleman is best known for her role as Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
Sentence 1: While using Muppet characters to act out educational principles, primarily Grover and other Muppet monsters, "Monsterpiece Theater" is also a parody of the similarly acclaimed PBS show "Masterpiece Theatre", now known simply as "Masterpiece". The theme song is also a modified version of "Fanfare-Rondeau", the "Masterpiece" theme song, only with trumpets and a much more upbeat tempo.
  Fact 1.0: 'Monsterpiece Theater' uses Muppet characters to act out educational principles.
  Fact 1.1: The Muppet characters used in 'Monsterpiece Theater' are primarily Grover and other Muppet monsters.
  Fact 1.2: 'Monsterpiece Theater' is a parody of the similarly acclaimed PBS show 'Masterpiece Theatre'.
  Fact 1.3: 'Masterpiece Theatre' is now known simply as 'Masterpiece'.
  Fact 1.4: The theme song of 'Monsterpiece Theater' is a modified version of 'Fanfare-Rondeau'.
  Fact 1.5: 'Fanfare-Rondeau' is the 'Masterpiece' theme song.
  Fact 1.6: The theme song of 'Monsterpiece Theater' has trumpets and a much more upbeat tempo.
Sentence 2: Victoria (Alexandrina Victoria; 24 May 1819 -- 22 January 1901) was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death. On 1 May 1876, she adopted the additional title of Empress of India.
  Fact 2.0: Victoria (Alexandrina Victoria) was born 24 May 1819.
  Fact 2.1: Victoria died 22 January 1901.
  Fact 2.2: Victoria was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death.
  Fact 2.3: On 1 May 1876, Victoria adopted the additional title of Empress of India.

Retrieved items:
<item 1>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 1>

<item 2>
Annie Esmond
Esmond was born in Surrey, England. She made her stage debut in pantomime in Sheffield in 1891 and later appeared on the American as well as British stage for
many years before going into silent films and later talkies. She became a prolific supporting actress in films, often playing servants and nannies, as in "Dear
Octopus" (1943).
</item 2>

<item 3>
Lesley Joseph
Lesley Diana Joseph (born 14 October 1945) is an English actress and broadcaster, known for playing Dorien Green in the television sitcom Birds of a Feather
from 1989 to 1998, and again since 2014. Other television credits include Absurd Person Singular (1985) and Night and Day (2001 -- 03). Her stage roles include
UK touring productions of Thoroughly Modern Millie (2005), Calendar Girls (2011) and Annie (2015). In 2018, she was nominated for the Olivier Award for Best
Supporting Actress in a Musical, for the original West End production of Young Frankenstein.
</item 3>

<item 4>
Monsterpiece Theater
While using Muppet characters to act out educational principles, primarily Grover and other Muppet monsters, "Monsterpiece Theater" is also a parody of the
similarly acclaimed PBS show "Masterpiece Theatre", now known simply as "Masterpiece". The theme song is also a modified version of "Fanfare-Rondeau", the
"Masterpiece" theme song, only with trumpets and a much more upbeat tempo.
</item 4>

<item 5>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 5>

<item 6>
Alice in Wonderland (2010 film)
Helena Bonham Carter as The Red Queen. She is an amalgamation of two Carroll characters: the Red Queen and the Queen of Hearts. Her first name is a play on the
word irascible because she is easily irritated, obstreperous, impatient, and quick to anger. Bonham Carter's head was digitally increased to three times its
original size on screen. The character hates animals, and chooses to use them as servants and furniture. It is implied that the Red Queen beheaded her former
husband, the King. The actress took inspiration from her young daughter Nell, a toddler, stating that, ``The Red Queen is just like a toddler, because she's got
a big head and she's a tyrant. ''
</item 6>

<item 7>
Jenna Coleman
Jenna - Louise Coleman (born 27 April 1986), professionally known as Jenna Coleman, is an English actress and model. Notable for her work in British television,
she is best known for her roles as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009), Clara Oswald, companion to the Eleventh and Twelfth Doctors in the
science fiction series Doctor Who (2012 -- 2015, 2017) and Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
</item 7>

<item 8>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 8>

<item 9>
Lady Godiva Rides Again
The film is most notable for the presence of actresses who were later to become famous. Diana Dors, who appears as a beauty queen, was later marketed as the
film's star. It also features Joan Collins in her film debut as an uncredited beauty contestant. Ruth Ellis, the last woman to be executed in England, also
appears as an uncredited beauty queen. Ruth, who was four months pregnant at the time, had dyed her hair black and had styled it into a bob.
</item 9>

<item 10>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 10>
=== END ITEM id=8498c8ec3fc54ec6 ===

=== ITEM id=0228e824b9f48a18 ===
Gold sentences and facts:
Sentence 0: "Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con Lola".
  Fact 0.0: 'Desde El Principio' also came to be the duo's final album for the Sony Music Entertainment label.
  Fact 0.1: The duo had been signed to the label for some fifteen years.
  Fact 0.2: The label went through a series of mergers in various forms.
  Fact 0.3: The label was at various times CBS Records Spain, Epic Records Spain, and CBS-Epic Spain.
  Fact 0.4: The label was eventually a sublabel of Sony Music Spain.
  Fact 0.5: Sony Music Spain is today a subsidiary of the multinational Sony BMG Music Entertainment conglomerate.
  Fact 0.6: In 2006, Azúcar Moreno returned to their previous label, EMI Music.
  Fact 0.7: In 2006, Azúcar Moreno released the album 'Bailando Con Lola' on EMI Music.
Sentence 1: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 1.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 1.1: Sony Music Entertainment is managed and operated by Sony Corporation of America (SCA).
  Fact 1.2: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 1.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 1.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 1.5: In 1966, the company was reorganized to become CBS Records.
  Fact 1.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 1.7: In 1991, Sony renamed the company SME.
  Fact 1.8: Sony Music Entertainment is the world's second largest recorded music company, after Universal Music Group.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The Portolà party camped near the present-day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.5: The feast day of Saint Monica is actually May 4.
  Fact 3.6: Another version says the city was named by Juan Crespí on account of a pair of springs.
  Fact 3.7: The springs were the Kuruvungna Springs (Serra Springs).
  Fact 3.8: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Twelve Days of Christmas
Twelve Days of Christmas The Adoration of the Magi. Fresco in the Lower Church of the Basilica of San Francesco d'Assisi in Assisi, Italy Observed by Christians
Type Christian Observances Varies by denomination, culture, and nation Date 25 December -- 5 January, inclusive Frequency annual Related to Christmas Day,
Christmastide, Twelfth Night, Epiphany, and Epiphanytide
</item 1>

<item 2>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 2>

<item 3>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 3>

<item 4>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 4>

<item 5>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 5>

<item 6>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 6>

<item 7>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 7>

<item 8>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 8>

<item 9>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 9>

<item 10>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 10>
=== END ITEM id=0228e824b9f48a18 ===

=== ITEM id=698d0c89ce0a416b ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 0.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor.
  Fact 0.2: The Indonesia–Timor Leste Commission on Truth and Friendship was established in August 2005.
  Fact 0.3: The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999.
  Fact 0.4: The commission sought to find the 'conclusive truth' behind the events.
  Fact 0.5: The commission held private hearings and document reviews.
  Fact 0.6: The commission handed in its final report on July 15, 2008.
  Fact 0.7: The commission handed its final report to the presidents of both nations.
  Fact 0.8: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 0.9: The report provided the first acknowledgement by the government of Indonesia of human rights violations committed by state institutions in Timor.
  Fact 0.10: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 1.0: The Democratic Republic of Timor-Leste has the Tetum name Repúblika Demokrátika Timór Lorosa'e.
  Fact 1.1: The Democratic Republic of Timor-Leste has the Portuguese name República Democrática de Timor-Leste.
  Fact 1.2: The motto of Timor-Leste is 'Unidade, Acção, Progresso' in Portuguese.
  Fact 1.3: The motto of Timor-Leste is 'Unidade, Asaun, Progresu' in Tetum.
  Fact 1.4: The motto means 'Unity, Action, Progress' in English.
  Fact 1.5: The anthem of Timor-Leste is 'Pátria', meaning 'Fatherland' in English.
  Fact 1.6: The capital and largest city of Timor-Leste is Dili.
  Fact 1.7: Dili is located at coordinates 8°20′S 125°20′E (8.34°S 125.34°E).
  Fact 1.8: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 1.9: The national languages of Timor-Leste include Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 1.10: In 2010, 96.9% of the religious population of Timor-Leste was Roman Catholic.
  Fact 1.11: In 2010, 3.1% of the religious population of Timor-Leste followed other religions.
  Fact 1.12: The demonym for people of Timor-Leste is East Timorese or Timorese.
  Fact 1.13: Maubere is an informal demonym for people of Timor-Leste.
  Fact 1.14: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 1.15: The president of Timor-Leste is Francisco Guterres.
  Fact 1.16: The prime minister of Timor-Leste is Mari Alkatiri.
  Fact 1.17: The legislature of Timor-Leste is the National Parliament.
  Fact 1.18: Timor-Leste was formed from Portuguese Timor, which dates to the 16th century.
  Fact 1.19: Timor-Leste declared independence on 28 November 1975.
  Fact 1.20: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 1.21: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 1.22: Timor-Leste restored its independence on 20 May 2002.
  Fact 1.23: The total area of Timor-Leste is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 1.24: Timor-Leste has negligible water area.
  Fact 1.25: The 2015 census population of Timor-Leste was 1,167,242.
  Fact 1.26: The population density of Timor-Leste is 78 per km² (202.0 per sq mi).
  Fact 1.27: The 2017 estimated total GDP (PPP) of Timor-Leste is $4.567 billion.
  Fact 1.28: The 2017 estimated per capita GDP (PPP) of Timor-Leste is $5,479, ranked 148th.
  Fact 1.29: The 2014 estimated total nominal GDP of Timor-Leste is $2.498 billion.
  Fact 1.30: The 2014 estimated per capita nominal GDP of Timor-Leste is $3,330.
  Fact 1.31: The HDI of Timor-Leste in 2015 was 0.605, medium, ranked 133rd.
  Fact 1.32: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 1.33: Timor-Leste is in the UTC + 9 time zone.
  Fact 1.34: Timor-Leste drives on the left.
  Fact 1.35: The calling code of Timor-Leste is +670.
  Fact 1.36: The ISO 3166 code of Timor-Leste is TL.
  Fact 1.37: The internet top-level domain of Timor-Leste is .tl.
  Fact 1.38: The website of Timor-Leste is timor-leste.gov.tl.
  Fact 1.39: Fifteen further national languages are recognised by the Constitution of Timor-Leste.
  Fact 1.40: Centavo coins are also used in Timor-Leste.
  Fact 1.41: The code 'tp' has been phased out.
Sentence 2: Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
  Fact 2.0: Ambelau or Ambalau is a volcanic island in the Banda Sea.
  Fact 2.1: Ambelau is within the Maluku Islands of Indonesia.
  Fact 2.2: The island forms an administrative district.
  Fact 2.3: The Ambelau administrative district is part of South Buru Regency.
  Fact 2.4: The Ambelau administrative district is part of Maluku province, Indonesia.
  Fact 2.5: Ambelau has a land area of 201.7 km².
  Fact 2.6: Ambelau had a population of 6,846 at the 2010 Census.
  Fact 2.7: The administrative center of Ambelau is Wailua.
  Fact 2.8: Wailua is a settlement located at the south of the island.
  Fact 2.9: About half of the island's population is indigenous Ambelau people who speak Ambelau language.
  Fact 2.10: The other half of the island's population are mostly immigrants from the nearby Maluku Islands and Java.

Retrieved items:
<item 1>
Mali
Until the military coup of 22 March 2012 and a second military coup in December 2012, Mali was a constitutional democracy governed by the Constitution of 12
January 1992, which was amended in 1999. The constitution provides for a separation of powers among the executive, legislative, and judicial branches of
government. The system of government can be described as "semi-presidential". Executive power is vested in a president, who is elected to a five-year term by
universal suffrage and is limited to two terms.
</item 1>

<item 2>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 2>

<item 3>
Ambelau
Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the
South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative
center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak
Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
</item 3>

<item 4>
Juan Mayr
Juan Mayr Maldonado (born 27 May 1952) is a Colombian photographer and environmentalist currently serving as Ambassador of Colombia to Germany. From 1993 to
1996, Mayr was elected Vice President of the World Conservation Union. In 1998 he became Minister of Environment of Colombia. He has also been president of the
United Nations' conference on Biosafety.
</item 4>

<item 5>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 5>

<item 6>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 6>

<item 7>
Johan Ferrier
Johan Henri Eliza Ferrier (12 May 1910 – 4 January 2010) was a Surinamese politician who served as the 1st President of Suriname from 25 November 1975 to 13
August 1980. He was that country's last governor before independence, from 1968 to 1975, and first president after it gained independence from the Netherlands.
</item 7>

<item 8>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 8>

<item 9>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 9>

<item 10>
Republic of the Congo
The Republic of the Congo ( , ), also known as Congo-Brazzaville, the Congo Republic, West Congo, ROC or simply the Congo, is a country located in the western
coast of Central Africa. It is bordered by five countries: Gabon to its west; Cameroon to its northwest and the Central African Republic to its northeast; the
Democratic Republic of the Congo to the southeast and the Angolan exclave of Cabinda to its south; and the Atlantic Ocean to its southwest.
</item 10>

<item 11>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 11>

<item 12>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 12>

<item 13>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 13>

<item 14>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 14>

<item 15>
Republic of the Congo
The Republic of the Congo (French: République du Congo), also known as the Congo - Brazzaville, the Congo Republic, West Congo, the former French Congo, or
simply the Congo, is a country in Central Africa. It is bordered by five countries: Gabon and the Atlantic Ocean to the west; Cameroon to the northwest; the
Central African Republic to the northeast; the Democratic Republic of the Congo to the east and south; and the Angolan exclave of Cabinda to the southwest.
</item 15>

<item 16>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 16>

<item 17>
Frédéric Bintsamou
In April 2007, Bintsamou signed a peace agreement with the central government in Brazzaville. Under the agreement, Bintsamou was to disband his militia in
exchange for a position as a deputy minister responsible for peace and reparations.
</item 17>

<item 18>
GEPetrol
GEPetrol is the national oil company of the Equatorial Guinea. The company was founded in 2002 after the writing of a presidential decree. The company reports
to the Ministry of Mines, Industry and Energy. GEPetrol's director is Antonio Engonga Oburu. The company maintains offices in Malabo and in London.
</item 18>

<item 19>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 19>

<item 20>
Saint Barthélemy
Saint Barthélemy was for many years a French commune forming part of Guadeloupe, which is an overseas region and department of France. Through a referendum in
2003, island residents sought separation from the administrative jurisdiction of Guadeloupe, and it was finally accomplished in 2007. The island of Saint
Barthélemy became an Overseas Collectivity (COM). A governing territorial council was elected for its administration, which has provided the island with a
certain degree of autonomy. The Hotel de Ville, which was the town hall, is now the Hotel de la Collectivité. A senator represents the island in Paris. St.
Barthélemy has retained its free port status.
</item 20>

<item 21>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 21>

<item 22>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 22>

<item 23>
Jibrell Ali Salad
President Jibrell Ali Salaad was born 1939 in Laasqoray in Sanaag region of Somalia. His full name is Jibrell Ali Salaad Aadan Garaad Awl. He is a member of the
Warsangeli Royal family, one of the oldest royal dynasties in Somalia which dates back to the 13th century.
</item 23>

<item 24>
Mali
In January 2012, an armed conflict broke out in northern Mali, which Tuareg rebels took control of by April and declared the secession of a new state, Azawad.
The conflict was complicated by a military coup that took place in March and later fighting between Tuareg and Islamist rebels. In response to Islamist
territorial gains, the French military launched Opération Serval in January 2013. A month later, Malian and French forces recaptured most of the north.
Presidential elections were held on 28 July 2013, with a second round run-off held on 11 August, and legislative elections were held on 24 November and 15
December 2013.
</item 24>

<item 25>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 25>

<item 26>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 26>

<item 27>
Barthélemy Boganda
Barthélemy Boganda (4 April 1910 – 29 March 1959) was the leading nationalist politician of what is now the Central African Republic. Boganda was active prior
to his country's independence, during the period when the area, part of French Equatorial Africa, was administered by France under the name of Oubangui-Chari.
He served as the first Prime Minister of the Central African Republic autonomous territory.
</item 27>

<item 28>
Mohamed Kakay
Alhaji Mohamed Kakay is a Sierra Leonean politician who is a member of parliament of Sierra Leone representing his hometown of Koinadugu District, one of the
five districts that make up the Northern Province. Kakay is from the Mandingo ethnic group.
</item 28>

<item 29>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 29>

<item 30>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 30>

<item 31>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 31>

<item 32>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 32>

<item 33>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 33>

<item 34>
Adélie Land
Adélie Land ("French: Terre Adélie") is a claimed territory on the continent of Antarctica. It stretches from a coastline area along the Great Southern Ocean
inland all the way to the South Pole. France administrates it as one of five districts of the French Southern and Antarctic Lands since 1955 and apply the
Antarctic Treaty System rules since 1961. Article 4 deals with territorial claims, and although it does not renounce or diminish any preexisting claims to
sovereignty, it also does not prejudice the position of Contracting Parties in their recognition or non-recognition of territorial sovereignty. France has had a
permanent station in Adélie Land since April 9, 1950. The current Dumont d'Urville Station has a winter population around 33, but this goes up to about 78
during the Antarctic summer.
</item 34>

<item 35>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 35>

<item 36>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 36>

<item 37>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 37>

<item 38>
Vangjush Dako
Vangjush Dako is the current mayor of the city of Durrës, Albania. He was elected to the post following the February 2007 local elections. He is a member of the
Socialist Party of Albania.
</item 38>

<item 39>
United Nations General Assembly resolution ES-10/L.22
On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel
Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises
Jerusalem as a national capital nor has an embassy there).
</item 39>

<item 40>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 40>

<item 41>
David Dacko
David Dacko (; 24 March 1930 – 20 November 2003) was a Central African politician who served as the 1st President of the Central African Republic from 14 August
1960 to 1 January 1966, and 3rd President from 21 September 1979 to 1 September 1981. After his second removal from power in a "coup d'état" led by General
André Kolingba, he pursued an active career as an opposition politician and presidential candidate with many loyal supporters; Dacko was an important political
figure in the country for over 50 years.
</item 41>

<item 42>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 42>

<item 43>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 43>

<item 44>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 44>

<item 45>
Maxime Bono
Maxime Bono (born 1 November 1947 in Algiers, Algeria) is a French politician and a member of the Socialist Party. He has been mayor of La Rochelle from April
1999 to April 2014, president of the Agglomeration community of La Rochelle from January 2000 to April 2014 and a MP of the Charente-Maritime's 1st constituency
from April 1999 until June 2012. During his two mandates, he was a member of the Socialist, Radical, Citizen and Miscellaneous Left parliamentary group.
</item 45>

<item 46>
Republic of the Congo
The capital, Brazzaville, is located on the Congo River, in the south of the country, immediately across from Kinshasa, the capital of the Democratic Republic
of the Congo.
</item 46>

<item 47>
French Algeria
Shortly after Louis Philippe's constitutional monarchy was overthrown in the revolution of 1848, the new government of the Second Republic ended Algeria's
status as a colony and declared in the 1848 Constitution the occupied lands an integral part of France. Three civil territories -- Alger, Oran, and Constantine
-- were organized as Departments of France (local administrative units) under a civilian government. This made them a part of France proper as opposed to a
colony. For the first time, French citizens in the civil territories elected their own councils and mayors; Muslims had to be appointed, could not hold more
than one - third of council seats, and could not serve as mayors or assistant mayors. The administration of territories outside the zones settled by colons
remained under the French Army. Local Muslim administration was allowed to continue under the supervision of French Army commanders, charged with maintaining
order in newly pacified regions, and the bureaux arabes. Theoretically, these areas were closed to European colonization.
</item 47>

<item 48>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 48>

<item 49>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 49>

<item 50>
Saint Helena
Executive authority in Saint Helena is vested in Queen Elizabeth II and is exercised on her behalf by the Governor of Saint Helena. The Governor is appointed by
the Queen on the advice of the British government. Defence and Foreign Affairs remain the responsibility of the United Kingdom.
</item 50>
=== END ITEM id=698d0c89ce0a416b ===
