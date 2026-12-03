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

=== ITEM id=1b74bf7e08ebc454 ===
Gold sentences and facts:
Sentence 0: The Pacific Century was a 1992 PBS Emmy Award winning ten-part documentary series narrated by Peter Coyote about the rise of the Pacific Rim economies. Alex Gibney was the writer for the series, and Frank Gibney, his father, wrote the companion trade book, "The Pacific Century: America and Asia in a Changing World". The companion college textbook, "Pacific Century: The Emergence of Modern Pacific Asia," was written and edited by E. Mark Borthwick. The series was a co-production of the Pacific Basin Institute and KCTS-TV in Seattle. Principle funding was provided by the Annenberg Foundation.
  Fact 0.0: The Pacific Century was a 1992 PBS Emmy Award winning ten-part documentary series.
  Fact 0.1: The Pacific Century was narrated by Peter Coyote.
  Fact 0.2: The Pacific Century is about the rise of the Pacific Rim economies.
  Fact 0.3: Alex Gibney was the writer for The Pacific Century series.
  Fact 0.4: Frank Gibney, father of Alex Gibney, wrote the companion trade book 'The Pacific Century: America and Asia in a Changing World'.
  Fact 0.5: The companion college textbook 'Pacific Century: The Emergence of Modern Pacific Asia' was written and edited by E. Mark Borthwick.
  Fact 0.6: The Pacific Century series was a co-production of the Pacific Basin Institute and KCTS-TV in Seattle.
  Fact 0.7: Principal funding for The Pacific Century was provided by the Annenberg Foundation.
Sentence 1: Victoria (Alexandrina Victoria; 24 May 1819 -- 22 January 1901) was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death. On 1 May 1876, she adopted the additional title of Empress of India.
  Fact 1.0: Victoria (Alexandrina Victoria) was born on 24 May 1819.
  Fact 1.1: Victoria died on 22 January 1901.
  Fact 1.2: Victoria was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death.
  Fact 1.3: On 1 May 1876, Victoria adopted the additional title of Empress of India.
Sentence 2: Jenna - Louise Coleman (born 27 April 1986), professionally known as Jenna Coleman, is an English actress and model. Notable for her work in British television, she is best known for her roles as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009), Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012 -- 2015, 2017) and Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
  Fact 2.0: Jenna-Louise Coleman was born on 27 April 1986.
  Fact 2.1: Jenna-Louise Coleman is professionally known as Jenna Coleman.
  Fact 2.2: Jenna Coleman is an English actress and model.
  Fact 2.3: Jenna Coleman is notable for her work in British television.
  Fact 2.4: Jenna Coleman is best known for her role as Jasmine Thomas in the soap opera Emmerdale (2005-2009).
  Fact 2.5: Jenna Coleman is best known for her role as Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012-2015, 2017).
  Fact 2.6: Jenna Coleman is best known for her role as Queen Victoria in the ITV biographical drama series Victoria (2016-present).

Retrieved items:
<item 1>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 1>

<item 2>
The Poor Boob
The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film
stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount
Pictures.
</item 2>

<item 3>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 3>

<item 4>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 4>

<item 5>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 5>

<item 6>
Fire Over England
Fire Over England (aka Gloriana) is a 1937 London Film Productions film drama, notable for providing the first pairing of Laurence Olivier and Vivien Leigh. It
was directed by William K. Howard and written by Clemence Dane from the novel "Fire Over England" by AEW Mason. Leigh's performance in the film helped to
convince David O. Selznick to cast her as Scarlett O'Hara in his production of "Gone with the Wind". The film is an historical drama set during the reign of
Elizabeth I focusing on England's victory over the Spanish Armada.
</item 6>

<item 7>
Darlings of the Gods
Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where
Olivier and Leigh met Peter Finch.
</item 7>

<item 8>
The Good Doctor (TV series)
The Good Doctor began airing on September 25, 2017, on ABC in the United States, and on CTV in Canada. Sky Living acquired the broadcast rights for the United
Kingdom and Ireland. Seven Network airs the series in Australia.. Wowow, the largest Japanese private satellite and pay - per - view television network in Japan
acquired the rights to broadcast the series beginning in April 2018.
</item 8>

<item 9>
The Paradine Case
The Paradine Case is a 1947 American film noir courtroom drama film, set in England, directed by Alfred Hitchcock and produced by David O. Selznick. The
screenplay was written by Selznick and an uncredited Ben Hecht, from an adaptation by Alma Reville and James Bridie of the novel by Robert Smythe Hichens. The
film stars Gregory Peck, Ann Todd, Alida Valli, Charles Laughton, Charles Coburn, Ethel Barrymore and Louis Jourdan. It tells of an English barrister who falls
in love with a woman who is accused of murder, and how it affects his relationship with his wife.
</item 9>

<item 10>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 10>

<item 11>
BBC Television
On 1 September 1939, two days before Britain declared war on Germany, the station was taken off air with little warning; the government was concerned that the
VHF transmissions would act as a beacon to enemy aircraft homing in on London. Also, many of the television service's technical staff and engineers would be
needed for the war effort, in particular on the radar programme. The last programme transmitted was a Mickey Mouse cartoon, Mickey's Gala Premier (1933), which
was followed by test transmissions; this account refuted the popular memory according to which broadcasting was suspended before the end of the cartoon.
</item 11>

<item 12>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 12>

<item 13>
Turner Classic Movies
The network's programming season runs from February until the following March of each year when a retrospective of Oscar-winning and Oscar-nominated movies is
shown, called 31 Days of Oscar. As a result of its devoted format to classic feature films, viewers that are interested in tracing the career development of
actresses such as Barbara Stanwyck or Greta Garbo or actors like Cary Grant or Humphrey Bogart have the unique opportunity to see most of the films that were
made during their careers, from beginning to end. Turner Classic Movies presents many of its features in their original aspect ratio (widescreen or full screen)
whenever possible – widescreen films broadcast on TCM are letterboxed on the network's standard definition feed. TCM also regularly presents widescreen
presentations of films not available in the format on any home video release.
</item 13>

<item 14>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 14>

<item 15>
Edelweiss (song)
A performance by Jeanette Olsson is used as the opening sequence music for the Amazon Original Series The Man in the High Castle.
</item 15>

<item 16>
Lady Godiva Rides Again
The film is most notable for the presence of actresses who were later to become famous. Diana Dors, who appears as a beauty queen, was later marketed as the
film's star. It also features Joan Collins in her film debut as an uncredited beauty contestant. Ruth Ellis, the last woman to be executed in England, also
appears as an uncredited beauty queen. Ruth, who was four months pregnant at the time, had dyed her hair black and had styled it into a bob.
</item 16>

<item 17>
The Pacific Century
The Pacific Century was a 1992 PBS Emmy Award winning ten-part documentary series narrated by Peter Coyote about the rise of the Pacific Rim economies. Alex
Gibney was the writer for the series, and Frank Gibney, his father, wrote the companion trade book, "The Pacific Century: America and Asia in a Changing World".
The companion college textbook, "Pacific Century: The Emergence of Modern Pacific Asia," was written and edited by E. Mark Borthwick. The series was a
co-production of the Pacific Basin Institute and KCTS-TV in Seattle. Principle funding was provided by the Annenberg Foundation.
</item 17>

<item 18>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 18>

<item 19>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 19>

<item 20>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 20>

<item 21>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 21>

<item 22>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 22>

<item 23>
The Proud and Profane
The Proud and Profane is a 1956 dramatic war romance made by William Perlberg-George Seaton Productions for Paramount Pictures. It was directed by George Seaton
and produced by William Perlberg, from a screenplay by George Seaton, based on the 1953 novel "The Magnificent Bastards" by Lucy Herndon Crockett. The film
stars William Holden and Deborah Kerr with Thelma Ritter, Dewey Martin, William Redfield and Peter Hansen in supporting roles.
</item 23>

<item 24>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 24>

<item 25>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 25>

<item 26>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 26>

<item 27>
American Chronicles
American Chronicles is a documentary television program that was broadcast by Fox Broadcasting Company as part of its 1990 fall lineup.
</item 27>

<item 28>
Pacific War
It is generally considered that the Pacific War began on 7/8 December 1941, on which date Japan invaded Thailand and attacked the British possessions of Malaya,
Singapore, and Hong Kong as well as the United States military bases in Hawaii, Wake Island, Guam and the Philippines. Some historians contend that the conflict
in Asia can be dated back to 7 July 1937 with the beginning of the Second Sino-Japanese War between the Empire of Japan and the Republic of China, or possibly
19 September 1931, beginning with the Japanese invasion of Manchuria. However, it is more widely accepted that the Pacific War itself started in early December
1941, with the Sino-Japanese War then becoming part of it as a theater of the greater World War II.[nb 9]
</item 28>

<item 29>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 29>

<item 30>
The King's Speech
The King's Speech is a 2010 British historical drama film directed by Tom Hooper and written by David Seidler. Colin Firth plays the future King George VI who,
to cope with a stammer, sees Lionel Logue, an Australian speech and language therapist played by Geoffrey Rush. The men become friends as they work together,
and after his brother abdicates the throne, the new king relies on Logue to help him make his first wartime radio broadcast on Britain's declaration of war on
Germany in 1939.
</item 30>

<item 31>
Twilight of a Nation
Twilight of a Nation is a Hong Kong television series based on the events of the Taiping Rebellion and the rise and fall of the Taiping Heavenly Kingdom during
the late Qing dynasty. The 45 episodes long series was produced by Siu Sang and was first aired on TVB Jade in Hong Kong in November 1988. It was broadcast
again on TVB in 1996. The theme songs and insert songs in the series were performed by Roman Tam.
</item 31>

<item 32>
The Big Broadcast of 1936
The Big Broadcast of 1936 is a 1935 American comedy film directed by Norman Taurog, and is the second in the series of Big Broadcast movies.
</item 32>

<item 33>
PGA Tour on ABC
PGA Tour on ABC is the "de facto" branding used for telecasts of the main professional golf tournaments of the PGA Tour on the American Broadcasting Company
(ABC) television network in the United States. ABC broadcast the PGA Tour from 1966 to 2006. From 1962 to 2009, ABC served as the broadcast home of The Open
Championship. The British Open on ABC was the longest-running entertainment program in ABC's history and the last-surviving ABC program to debut in the "circle
a" era. ABC also held the broadcast rights of the US Open from 1966 through 1994. and the PGA Championship from 1965 until 1990.
</item 33>

<item 34>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 34>

<item 35>
Pocahontas (1995 film)
In the Powhatan tribe in Tsenacommacah, North America, Pocahontas, the daughter of Chief Powhatan, fears being possibly wed to Kocoum, a brave warrior whom she
sees as too serious for her own free - spirited personality. Powhatan gives Pocahontas her mother's necklace as a present. Pocahontas, along with her friends,
the raccoon Meeko and hummingbird Flit, visit Grandmother Willow, a spiritual talking willow tree, and speaks of a dream involving a spinning arrow, and her
confusion regarding what her path in life should be. Grandmother Willow then alerts Pocahontas to the arriving English.
</item 35>

<item 36>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 36>

<item 37>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 37>

<item 38>
Downton Abbey
The series, set in the fictional Yorkshire country estate of Downton Abbey between 1912 and 1926, depicts the lives of the aristocratic Crawley family and their
domestic servants in the post-Edwardian era -- with the great events in history having an effect on their lives and on the British social hierarchy. Events
depicted throughout the series include news of the sinking of the RMS Titanic in the first series; the outbreak of the First World War, the Spanish influenza
pandemic, and the Marconi scandal in the second series; the Irish War of Independence leading to the formation of the Irish Free State in the third series; the
Teapot Dome scandal in the fourth series; and the British general election of 1923, the Jallianwala Bagh massacre, and the Beer Hall Putsch in the fifth series.
The sixth and final series introduces the rise of the working class during the interwar period and hints towards the eventual decline of the British
aristocracy.
</item 38>

<item 39>
Julie (TV series)
Julie is an American sitcom starring Julie Andrews which aired on ABC from May 30 to July 4, 1992. Blake Edwards, then Andrews' husband, was the director and
executive producer of the series.
</item 39>

<item 40>
BBC Television
BBC Television returned on 7 June 1946 at 15:00. Jasmine Bligh, one of the original announcers, made the first announcement, saying, 'Good afternoon everybody.
How are you? Do you remember me, Jasmine Bligh?'. The Mickey Mouse cartoon of 1939 was repeated twenty minutes later.[unreliable source?] Alexandra Palace was
the home base of the channel until the early 1950s when the majority of production moved into the newly acquired Lime Grove Studios.[original research?]
</item 40>

<item 41>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 41>

<item 42>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 42>

<item 43>
Tess of the D'Urbervilles (2008 TV serial)
Tess of the D'Urbervilles is a 4-hour BBC television adaptation of Thomas Hardy's book of the same name. The script is by David Nicholls. It tells the story of
Tess Durbeyfield, a low-born country girl whose family find they have noble connections.
</item 43>

<item 44>
The Tea Ladies
The series was produced by the same company that at the time was producing Australian versions of UK comedy shows "Father, Dear Father" and "Doctor in the
House". The producer of these programs, William G. Stewart, had earlier produced a pilot episode for a UK situation comedy series based on a group of tea ladies
and resurrected the concept as "The Tea Ladies" in Australia.
</item 44>

<item 45>
Annie Esmond
Esmond was born in Surrey, England. She made her stage debut in pantomime in Sheffield in 1891 and later appeared on the American as well as British stage for
many years before going into silent films and later talkies. She became a prolific supporting actress in films, often playing servants and nannies, as in "Dear
Octopus" (1943).
</item 45>

<item 46>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 46>

<item 47>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 47>

<item 48>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 48>

<item 49>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 49>

<item 50>
Theater Television Network
The Theater Television Network was an early American television network founded in 1951. The network was not a traditional 1950s television network: unlike the
other TV networks that operated at that time, Theater Network programs were not broadcast into homes; instead, they aired at participating movie theaters.
</item 50>
=== END ITEM id=1b74bf7e08ebc454 ===

=== ITEM id=5a522c72c6aaf656 ===
Gold sentences and facts:
Sentence 0: The leader of the Solidarity movement, Lech Wałęsa, won the first round. However, he did not earn over 50% of the vote, which led to a runoff election. Wałęsa faced Polish - Canadian businessman Stanisław Tymiński in the second round, defeating him easily.
  Fact 0.0: Lech Wałęsa, leader of the Solidarity movement, won the first round.
  Fact 0.1: Lech Wałęsa did not earn over 50% of the vote.
  Fact 0.2: Lech Wałęsa's failure to earn over 50% of the vote led to a runoff election.
  Fact 0.3: Lech Wałęsa faced Polish-Canadian businessman Stanisław Tymiński in the second round.
  Fact 0.4: Lech Wałęsa defeated Stanisław Tymiński easily in the second round.
Sentence 1: The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will not be asked whether he told the truth".
  Fact 1.0: The Gleiwitz incident was part of a larger operation carried out by Abwehr and SS forces.
  Fact 1.1: Other orchestrated incidents were conducted along the Polish-German border at the same time as the Gleiwitz attack.
  Fact 1.2: The other orchestrated incidents included a house burning in the Polish Corridor and spurious propaganda.
  Fact 1.3: The project was called Operation Himmler.
  Fact 1.4: Operation Himmler comprised incidents giving the appearance of Polish aggression against Germany.
  Fact 1.5: German newspapers and politicians, including Adolf Hitler, had made accusations against Polish authorities for months before the 1939 invasion.
  Fact 1.6: The accusations were that Polish authorities organised or tolerated violent ethnic cleansing of ethnic Germans living in Poland.
  Fact 1.7: On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White), the invasion of Poland.
  Fact 1.8: The invasion of Poland precipitated World War II in Europe.
  Fact 1.9: Hitler cited the border incidents in a speech in the Reichstag on 1 September 1939.
  Fact 1.10: Hitler said three of the border incidents were very serious.
  Fact 1.11: Hitler cited the border incidents as justification for his invasion of Poland.
  Fact 1.12: On 22 August, Hitler told his generals, "I will provide a propagandistic casus belli."
  Fact 1.13: Hitler told his generals on 22 August, "Its credibility doesn't matter."
  Fact 1.14: Hitler told his generals on 22 August, "The victor will not be asked whether he told the truth."

Retrieved items:
<item 1>
1990 Polish presidential election
The leader of the Solidarity movement, Lech Wałęsa, won the first round. However, he did not earn over 50% of the vote, which led to a runoff election. Wałęsa
faced Polish - Canadian businessman Stanisław Tymiński in the second round, defeating him easily.
</item 1>

<item 2>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 2>

<item 3>
History of Germany (1945–1990)
The Cold War divided Germany between the Allies in the west and Soviets in the east. Germans had little voice in government until 1949 when two states emerged:
</item 3>

<item 4>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 4>

<item 5>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 5>

<item 6>
Konrad Adenauer
Konrad Hermann Joseph Adenauer (German: (ˈkɔnʁaːt ˈhɛɐ̯man ˈjoːzəf ˈaːdəˌnaʊ̯ɐ) (listen); 5 January 1876 -- 19 April 1967) was a German statesman who served as
the first Chancellor of the Federal Republic of Germany (West Germany) from 1949 to 1963. He led his country from the ruins of World War II to a productive and
prosperous nation that forged close relations with France, the United Kingdom and the United States. During his years in power West Germany achieved democracy,
stability, international respect and economic prosperity (``Wirtschaftswunder '', German for`` economic miracle''). He was the first leader of the Christian
Democratic Union (CDU), a Christian Democratic party that under his leadership became one of the most influential parties in the country.
</item 6>

<item 7>
Molotov–Ribbentrop Pact
The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that
neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol
that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential
"territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire
agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland
were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia,
Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of
Poland.
</item 7>

<item 8>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 8>

<item 9>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 9>

<item 10>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 10>
=== END ITEM id=5a522c72c6aaf656 ===
