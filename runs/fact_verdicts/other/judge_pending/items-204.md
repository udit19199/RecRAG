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

=== ITEM id=757c4a028b792478 ===
Gold sentences and facts:
Sentence 0:  Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
  Fact 0.0: Victoria died.
  Fact 0.1: The British throne passed to Victoria's eldest son Edward VII upon her death.
  Fact 0.2: Edward VII was a member of the House of Saxe-Coburg and Gotha through his father.
Sentence 1: The House of Saxe-Coburg and Gotha ( ; German: "") is a German dynasty that ruled the duchy of Saxe-Coburg and Gotha, which was one of the Ernestine duchies.
  Fact 1.0: The House of Saxe-Coburg and Gotha is a German dynasty.
  Fact 1.1: The House of Saxe-Coburg and Gotha ruled the duchy of Saxe-Coburg and Gotha.
  Fact 1.2: The duchy of Saxe-Coburg and Gotha was one of the Ernestine duchies.

Retrieved items:
<item 1>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion.

 Under common law, the Crown is inherited by a sovereign's children or by a childless sovereign's nearest collateral line.

 The Bill of Rights 1689 and the Act of Settlement 1701, restrict succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that
are in "communion with the Church of England".

 Spouses of Roman Catholics were disqualified from 1689 until the law was amended in 2015.

 Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 1>

<item 2>
Governance of England
There has not been a government of England since 1707 when the Kingdom of England ceased to exist as a sovereign state, as it merged with the Kingdom of
Scotland to form the Kingdom of Great Britain.

 Kingdom of Great Britain continued from 1707 until 1801 when it merged with the Kingdom of Ireland to form the United Kingdom of Great Britain and Ireland,
which itself became the United Kingdom of Great Britain and Northern Ireland (UK) in 1922 (in reality; in name in 1927) upon independence for most of the island
of Ireland.

 The UK since then has gone through significant change to its system of government, with devolved parliaments, assemblies and governments in Scotland, Wales and
Northern Ireland.

 England, however, remains under the full jurisdiction, on all matters, of the Parliament of the United Kingdom of Great Britain and Northern Ireland and the UK
government as no devolved administration has been created for England within the new structure.

 This situation has led to the anomaly, known as the West Lothian question, which is that Scottish Members of Parliament (MPs) are able to vote on legislation
that affects only England whereas English MPs can not vote on certain Scottish matters due to devolution.
</item 2>

<item 3>
House of Saxe-Coburg and Gotha
The House of Saxe-Coburg and Gotha ( ; German: "") is a German dynasty that ruled the duchy of Saxe-Coburg and Gotha, which was one of the Ernestine duchies.

 It is a cadet branch of the Saxon House of Wettin.
</item 3>

<item 4>
House of Hanover
The House of Hanover (or the Hanoverians ; German: "Haus Hannover" ) is a German royal dynasty that ruled the Electorate and then the Kingdom of Hanover, and
that also provided monarchs of Great Britain and Ireland from 1714 and ruled the United Kingdom until the death of Queen Victoria in 1901.

 Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
</item 4>

<item 5>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 5>

<item 6>
Line of succession to the former Romanian throne
The succession order to the throne of the Romanian monarchy, abolished since 1947, was regulated by the monarchical constitution of 1923 and the 1884 Law of the
Romanian Royal House Rules enacted pursuant to the 1866 Constitution of Romania which had confirmed the enthronement of Prince Karl (Carol) of
Hohenzollern-Sigmaringen.

 The defunct 1923 Constitution stipulated Salic law, according to which the throne was hereditary in King Carol I's legitimate descent and, if his male issue
failed, in the descent of his brothers of the Sigmaringen princely branch of the House of Hohenzollern, according to agnatic primogeniture and to the perpetual
exclusion of females and their descendants.

 The last monarch to reign in Romania was King Michael I, who was born in 1921, abdicated his throne on 30 December 1947 under coercion, and went into exile in
Switzerland.
</item 6>

<item 7>
Crown Prince of Thailand
The Crown Prince of Thailand (or Siam; Thai: สยามมกุฎราชกุมาร ; rtgs: Sayammakutratchakuman ) is a title held by the heir apparent to the Thai throne.

 First created by King Chulalongkorn (Rama V) in 1886, for his son Prince Maha Vajirunhis, the king's eldest son by a royal wife Queen Savang Vadhana.

 Prior to this, the Siamese throne did not have a law or formal system regulating the royal succession.

 In 1688 King Petracha of Ayutthaya created the title of Front Palace, which by the Rattanakosin period had become the main title granted to the heir
presumptive to the throne.

 However few Front Palaces have succeeded to the throne this way, with the exception of King Buddha Loetla Nabhalai (Rama II) in 1809.

 After the Front Palace crisis in 1875, the title of Front Palace was abolished and replaced with the title of Crown Prince, who became heir apparent to the
throne.
</item 7>

<item 8>
Principality of Calenberg
The Principality of Calenberg was a dynastic division of the Welf duchy of Brunswick-Lüneburg established in 1432.

 Calenberg was ruled by the House of Hanover from 1635 onwards; the princes received the ninth electoral dignity of the Holy Roman Empire in 1692.

 Their territory became the nucleus of the Electorate of Hanover, ruled in personal union with the Kingdom of Great Britain from 1714 onwards.

 The principality received its name from Calenberg Castle, a residence of the Brunswick dukes.
</item 8>

<item 9>
West Indies Federation
The territories that would have become part of the Federation eventually became the nine contemporary sovereign states of Antigua and Barbuda, Barbados,
Dominica, Grenada, Jamaica, Saint Kitts and Nevis, Saint Lucia, Saint Vincent and the Grenadines, and Trinidad and Tobago; with Anguilla, Montserrat, the Cayman
Islands, and Turks and Caicos Islands becoming British overseas territories.

 British Guiana (Guyana) and British Honduras (Belize) held observer status within the West Indies Federation.
</item 9>

<item 10>
Prince Hridayendra of Nepal
Prince Hridayendra Bir Bikram Shah Dev of Nepal (Nepali: हृदयेन्द्र शाह )(born 30 July 2002) was a member of the Nepalese Royal Family (now abolished) and was
the second in line to the then Nepal's royal throne.

 The monarchy was officially abolished on 28 May 2008.

 Until the abolition of the monarchy he was known in Nepal by the title Nava Yuvaraj.
</item 10>

<item 11>
Prince Christian of Hanover (born 1985)
Prince Christian of Hanover (Christian Heinrich Clemens Paul Frank Peter Welf Wilhelm-Ernst Friedrich Franz Prince of Hanover, Duke of Brunswick and Lüneburg;
born 1 June 1985) is the younger son of Ernst August, Prince of Hanover, and his first wife Chantal Hochuli.

 He is the second in the line of succession to the former Hanoverian throne, after his elder brother Prince Ernst August.

 As a descendant of George III of the United Kingdom, Christian is also in the line of succession to the British throne.
</item 11>

<item 12>
Duke of Bedford
Duke of Bedford (named after Bedford, England) is a title that has been created six times (for five distinct people) in the Peerage of England.

 The first and second creations came in 1414 in favour of Henry IV's third son, John, who later served as regent of France.

 He was made Earl of Kendal at the same time and was made Earl of Richmond later the same year.

 The titles became extinct on his death in 1435.

 The third creation came in 1470 in favour of George Neville, nephew of Warwick the Kingmaker.

 He was deprived of the title by Act of Parliament in 1478.

 The fourth creation came 1478 in favour of George, the third son of Edward IV.

 He died the following year at the age of two.

 The fifth creation came in 1485 in favour of Jasper Tudor, half-brother of Henry VI and uncle of Henry VII.

 He had already been created Earl of Pembroke in 1452.

 However, as he was a Lancastrian, his title was forfeited between 1461 and 1485 during the predominance of the House of York.
</item 12>

<item 13>
Westminster system
The Westminster system is a parliamentary system of government modelled after that which developed in the United Kingdom.

 This term comes from the Palace of Westminster, the seat of the British parliament.
</item 13>

<item 14>
HMS Monmouth
Seven ships of the Royal Navy have been named HMS "Monmouth".

 Monmouth was the name of a castle and is now the name of a town in Wales; the name also recognises James Scott, 1st Duke of Monmouth, the "Black Duke".

 The first HMS "Monmouth" was named after the town but whilst the second one was being used the Monmouth Rebellion took place and this caused some concern to
the crew.

 Since that time, all of "Monmouth"s have had their names painted in black and the name and the crest are covered because of the shame of the Duke of Monmouth's
execution.

 Today the officers of the latest HMS "Monmouth" carry black handkerchiefs and the ship is known as the Black Duke.

 However the town of Monmouth still gives the freedom of the town to the ship's crew and talks of the "enduring link" between the town and the ship.
</item 14>

<item 15>
Duke of Bedford
He regained the earldom in 1485 when his nephew Henry VII came to the throne and was elevated to the dukedom the same year.

 He had no legitimate children and the titles became extinct on his death in 1495.
</item 15>

<item 16>
House of Oldenburg
The House of Oldenburg is a European dynasty of North German origin.

 It is one of Europe's most influential royal houses, with branches that rule or have ruled in Denmark, Iceland, Greece, Norway, Russia, Sweden, Schleswig,
Holstein, and Oldenburg.

 The current Queen of Denmark and King of Norway, the former King of Greece, the consorts of Greece and the United Kingdom, as well as the first twelve names in
the line of succession to the British throne, are all patrilineal members of the Glücksburg branch of this house.
</item 16>

<item 17>
Canada under British rule
Canada first came under British rule with the Treaty of Paris (1763) which ceded New France, of which Canada was a part, to the British Empire.

 Gradually, other territories, colonies, and provinces that were part of British North America would be added to Canada.

 The Royal Proclamation of 1763 enlarged the colony of Canada under the name of the Province of Quebec, which with the Constitutional Act 1791 became known as
The Canadas.

 With the Act of Union 1840 Upper and Lower Canada were joined to become the United Province of Canada.

 Later, with Confederation in 1867, the British maritime colonies of New Brunswick and Nova Scotia were joined with the British colony of Canada to form the
Dominion of Canada, which was subsequently divided into four provinces, Ontario, Quebec, New Brunswick, and Nova Scotia.

 A number of other British colonies, such as Newfoundland and British Columbia, and large territories such as Rupert's Land initially remained outside of the
newly formed federation.

 Over time, the remaining colonies and territories within British North America came under the control of Canada until the current geographic extent of the
country was reached when Newfoundland and Labrador joined Canada in 1949.
</item 17>

<item 18>
List of consorts of Tuscany
The Grand Duchy of Tuscany was founded in 1569.

 It succeeded the Duchy of Florence.

 The grand duchy was initially ruled by the House of Medici, until their extinction in 1737.

 The grand duchy passed to the House of Lorraine, and then, to its cadet branch, the House of Habsburg-Lorraine.

 The House of Habsburg Lorraine ruled Tuscany from 1765–1801, and then 1814–1859.
</item 18>

<item 19>
Canada under British rule
Although confederation in 1867 led to an enlarged Dominion with increased autonomy over domestic affairs, Canada still remained a colony within the British
Empire and was thus subordinate to the British Parliament until the enactment of the Statute of Westminster in 1931.

 This statute recognized Canada as an independent peer coequal with the United Kingdom, and thus provided the Parliament of Canada with legislative sovereignty
over all federal matters except the power to change the constitutional laws of Canada which remained under the purview of the Parliament of the United Kingdom.

 Canada's final vestige of legal dependence on the United Kingdom was terminated in 1982 with the enactment of the Canada Act, subsequently providing Canada
with full legal sovereignty completely independent of the United Kingdom.
</item 19>

<item 20>
Baron Plunket
Baron Plunket, of Newtown in the County of Cork, is a title in the Peerage of the United Kingdom.

 It was created in 1827 for the prominent Irish lawyer and Whig politician William Plunket.

 He served as Lord Chancellor of Ireland from 1830 and 1834 and again from 1835 to 1841.

 His eldest son, the second Baron, was Bishop of Tuam, Killala and Achonry between 1839 and 1866.

 He was succeeded by his younger brother, the third Baron.

 He was a barrister.

 His eldest son, the fourth Baron, served as Archbishop of Dublin between 1884 and 1897.

 He was succeeded by his eldest son, the fifth Baron.

 He was a diplomat and held office as Governor of New Zealand between 1904 and 1910.

 His grandson, Patrick, the seventh Baron, was Equerry to both King George VI and Queen Elizabeth II.

 He was succeeded by his younger brother, Robin who died in 2013 and was in turn succeeded by his nephew, Tyrone who was a Page of Honour to Queen Elizabeth II.
</item 20>
=== END ITEM id=757c4a028b792478 ===

=== ITEM id=f1657db03ca61f39 ===
Gold sentences and facts:
Sentence 0: A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.
  Fact 0.0: A Summer in the Cage is a documentary film.
  Fact 0.1: A Summer in the Cage was released in 2007.
  Fact 0.2: A Summer in the Cage is about a man's experiences with bipolar disorder.
Sentence 1: American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.
  Fact 1.0: American Hardcore: The History of American Punk Rock 1980-1986 is a documentary.
  Fact 1.1: American Hardcore: The History of American Punk Rock 1980-1986 was directed by Paul Rachman.
  Fact 1.2: American Hardcore: The History of American Punk Rock 1980-1986 was written by Steven Blush.

Retrieved items:
<item 1>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 1>

<item 2>
A Summer in the Cage
A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.

 The film follows the filmmaker's friend Sam and features an interview with mental health scholar Kay Redfield Jamison.

 It was directed by Benjamin Selkow.

 The documentary debuted on the Sundance Channel in 2007.
</item 2>

<item 3>
Punk's Not Dead (2007 film)
Punk's Not Dead is a 2007 documentary film directed by Susan Dynner, an American hardcore punk fan.

 The film claims to infiltrate American clubs, malls, recording studios, etc. where it sets out to claim hardcore punk and pop punk music is "thriving" from an
American perspective.

 Its content features performances largely from 1980s hardcore bands and MTV skate punk and pop punk/rock acts.

 It also includes various interviews and behind-the-scenes footage with the bands, labels and fans.
</item 3>

<item 4>
American Pie Presents: Band Camp
American Pie Presents: Band Camp (also known as American Pie: Band Camp) is a 2005 direct-to-DVD sex comedy film.

 It is the first installment in the "American Pie Presents" series and the fourth installment in the "American Pie" franchise.

 It was directed by Steve Rash and written by Brad Riddell.

 The film centers on Matt Stifler, younger brother of Steve Stifler.

 In this film, Matt is sent to the infamous band camp, where he is compelled to change his ways.
</item 4>

<item 5>
A broad film, television, documentary, and industry collection spans silent-era cinema through 2010, covering action, comedy, drama, horror, musicals, noir, and
more. Highlights include *The Razor’s Edge*, *The Little Foxes*, *Die Hard*, *Unbreakable*, *Signs*, *The Straight Story*, *West Side Story*, and *Rogue One*.
Documentaries address music, war, politics, disability, and culture. Profiles feature Bruce Willis, David
</item 5>

<item 6>
The entries cover American and British films from 1917–1950, spanning silent adventures, Westerns, musicals, comedies, mysteries, dramas, and film noir. Notable
works include *The Razor’s Edge*, *The Little Foxes*, *The Big House*, and *The Sea Beast*, a commercially successful *Moby-Dick* adaptation with a happy
ending. Directors featured include Arthur Lubin, Millard Webb, Lowell Sherman, Alan Crosland, and Elmer Cl
</item 6>

<item 7>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 7>

<item 8>
The entries cover diverse films and careers: crime drama *Deadfall* and its *Arsenal* follow-up; *Rogue One*’s rebels stealing Death Star plans; Mel Gibson,
Nicolas Cage, James Garner and Tom Cruise filmographies; Everest disaster drama *Everest*; integration-themed sports films *Remember the Titans* and *McFarland,
USA*; acclaimed *True Grit* and *The Hurt Locker*; espionage film *The Ipcress File*; Vietnam
</item 8>

<item 9>
Actuality film
The actuality film is a non-fiction film genre that, like the documentary film, uses footage of real events, places, and things, yet unlike the documentary is
not structured into a larger argument, picture of the phenomenon or coherent whole.

 In practice, actuality films preceded the emergence of the documentary.

 During the era of early cinema, actualities—usually lasting no more than a minute or two and usually assembled together into a program by an exhibitor—were
just as popular and prominent as their fictional counterparts.

 The line between "fact" and "fiction" was not so sharply drawn in early cinema as it would become after the documentary came to serve as the predominant
non-fiction filmmaking form.

 An actuality film is not like a newspaper article so much as it is like the still photograph that is published along with the article, with the major
difference being that it moves.

 Apart from the traveling actuality genre, actuality is one film genre that remains strongly related to still photography.
</item 9>

<item 10>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 10>

<item 11>
Hellfest (American music festival)
Hellfest was an American hardcore punk festival.

 Named for the intense summer heat at the show, the festival originally began featuring hardcore bands before crossing into several genres later on.

 Hellfest was known for its fan-friendly atmosphere, (including a lack of barriers, providing easy access to the stage for stage diving) and for its high
social-awareness, focusing on such causes as animal rights, with many attendees following the straight edge and/or vegan lifestyle.

 It continued as an annual event until it was cancelled in 2005.

 After its cancellation less than thirty-six hours before doors were scheduled to open on the festival's ninth year, some fans, unhappy with the inadequate
processing of refunds, filed small claims court lawsuits against promoter Keith Allen.
</item 11>

<item 12>
Deadfall (1993 film)
Deadfall is a 1993 crime drama film directed by Christopher Coppola.

 Coppola co-wrote the script with Nick Vallelonga.

 The film stars Michael Biehn, Nicolas Cage, Charlie Sheen, James Coburn, and Peter Fonda.

 It is also the prime influence on the song 'Deadfall', written by the American hardcore punk band Snot.

 A prequel/sequel, "Arsenal", starring Nicolas Cage as his character Eddie King, was released in 2017.
</item 12>

<item 13>
The entries cover documentaries on Boston hardcore (All Ages, 2012), punk (Punk’s Not Dead, 2007; American Hardcore, 2006), bipolar disorder, artistic aging,
slavery, archaeology, bookstores, and Charles Bukowski; plus Barbara Hammer’s autobiographical Tender Fictions. Fiction films include Bakshi’s acclaimed X-rated
Heavy Traffic, Heavyweights, several American Pie and Bring It On sequels, Schrader’s Hardcore, Blue Collar, and The
</item 13>

<item 14>
The Celluloid Closet
The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.

 The film is based on Vito Russo's book of the same name first published in 1981 and on lecture and film clip presentations he gave in 1972–1982.

 Russo had researched the history of how motion pictures, especially Hollywood films, had portrayed gay, lesbian, bisexual and transgender characters.
</item 14>

<item 15>
Heavy Traffic
Heavy Traffic is a 1973 American adult animated comedy-drama film written and directed by Ralph Bakshi.

 The film, which begins, ends, and occasionally combines with live-action, explores the often surreal fantasies of a young New York cartoonist named Michael
Corleone, using pinball imagery as a metaphor for inner-city life.

 "Heavy Traffic" was Bakshi and producer Steve Krantz's follow-up to the film "Fritz the Cat".

 Though producer Krantz made varied attempts to produce an R-rated film, "Heavy Traffic" was given an X rating by the MPAA.

 The film received positive reviews and is widely considered to be Bakshi's biggest critical success.
</item 15>

<item 16>
The entries survey documentaries, films, TV, and film-related concepts: Los Angeles hip-hop, Aboriginal country music, Latin American politics, oceans, nerd
culture, Iraqi life and war, Bougainville, education, disability, poetry, surfing, and family relationships. Featured works include *Gasland*, *Baghdad ER*,
*War/Dance*, *First Life*, and *The Coconut Revolution*. Several received major awards or nominations. The material also profiles filmmaker Wayne Coles-Janess
and defines
</item 16>

<item 17>
Combat Zone Wrestling
Combat Zone Wrestling (CZW) is an American independent wrestling promotion.

 In 1999, John Zandig and five of his students, Ric Blade, T.C.K, Lobo, Nick Gage, and Justice Pain (along with trainer Jon Dahmer) began to run professional
wrestling shows in New Jersey and Delaware, showcasing a brand of hardcore wrestling dubbed as "ultraviolence".

 Ladders, tables, steel folding chairs, thumbtacks, barbed wire, weed whackers, light tubes, panes of glass, and fire are all common elements of "ultraviolent
wrestling" in CZW.

 The company filled a niche for hardcore wrestling fans that had been left open by the folding of Extreme Championship Wrestling (ECW).

 CZW established themselves as the leading American hardcore wrestling promotion at the ECW Arena with their "Cage of Death 3" show in 2001, the year ECW
folded.
</item 17>

<item 18>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 18>

<item 19>
The entries span film, television, documentaries, and film distribution: Philippine series Sine Novela adapts Viva classics; The Doom Generation (1995) is Gregg
Araki’s violent “Teenage Apocalypse” film; Naked Gun 33⅓ concludes its comedy trilogy, while Naked City (1958–63) is a semi-documentary police drama. Night Life
is a zombie comedy; The Runaways portrays the band’s formation and Currie-Jett relationship. Consolidated Film Industries was
</item 19>

<item 20>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 20>
=== END ITEM id=f1657db03ca61f39 ===

=== ITEM id=516e9e0921bd7a89 ===
Gold sentences and facts:
Sentence 0: Deion Sanders Sanders in 2011 No. 21 , 37 Position : Cornerback Date of birth : ( 1967 - 08 - 09 ) August 9 , 1967 ( age 50 ) Place of birth : Fort Myers , Florida Height : 6 ft 1 in ( 1.85 m ) Weight : 198 lb ( 90 kg ) Career information High school : North Fort Myers ( FL ) College : Florida State NFL Draft : 1989 / Round : 1 / Pick : 5 Career history Atlanta Falcons ( 1989 -- 1993 ) San Francisco 49ers ( 1994 ) Dallas Cowboys ( 1995 -- 1999 ) Washington Redskins ( 2000 ) Baltimore Ravens ( 2004 -- 2005 ) Career highlights and awards 2 × Super Bowl champion ( XXIX , XXX ) 8 × Pro Bowl ( 1991 -- 1994 , 1996 -- 1999 ) 8 × First - team All - Pro ( 1991 -- 1994 , 1996 -- 1999 ) NFL Defensive Player of the Year ( 1994 ) NFL 1990s All - Decade Team Atlanta Falcons Ring of Honor Jim Thorpe Award ( 1988 ) 2 × Unanimous All - American ( 1987 , 1988 ) Florida State Seminoles No. 2 retired Career NFL statistics Interceptions : 53 Defensive touchdowns : 10 Return touchdowns : 9 Receptions : 60 Receiving yards : 784 Receiving touchdowns : 3 Player stats at NFL.com Player stats at PFR Pro Football Hall of Fame College Football Hall of Fame
  Fact 0.0: Deion Sanders is pictured in 2011.
  Fact 0.1: Deion Sanders' jersey numbers are No. 21 and No. 37.
  Fact 0.2: Deion Sanders' position is cornerback.
  Fact 0.3: Deion Sanders was born on August 9, 1967.
  Fact 0.4: Deion Sanders is listed as age 50.
  Fact 0.5: Deion Sanders was born in Fort Myers, Florida.
  Fact 0.6: Deion Sanders is 6 ft 1 in (1.85 m) tall.
  Fact 0.7: Deion Sanders weighs 198 lb (90 kg).
  Fact 0.8: Deion Sanders' high school is North Fort Myers (FL).
  Fact 0.9: Deion Sanders' college is Florida State.
  Fact 0.10: Deion Sanders was picked in round 1, pick 5 of the 1989 NFL Draft.
  Fact 0.11: Deion Sanders played for the Atlanta Falcons from 1989 to 1993.
  Fact 0.12: Deion Sanders played for the San Francisco 49ers in 1994.
  Fact 0.13: Deion Sanders played for the Dallas Cowboys from 1995 to 1999.
  Fact 0.14: Deion Sanders played for the Washington Redskins in 2000.
  Fact 0.15: Deion Sanders played for the Baltimore Ravens from 2004 to 2005.
  Fact 0.16: Deion Sanders is a 2-time Super Bowl champion, for Super Bowls XXIX and XXX.
  Fact 0.17: Deion Sanders is an 8-time Pro Bowl selection (1991-1994, 1996-1999).
  Fact 0.18: Deion Sanders is an 8-time First-team All-Pro (1991-1994, 1996-1999).
  Fact 0.19: Deion Sanders was NFL Defensive Player of the Year in 1994.
  Fact 0.20: Deion Sanders is named to the NFL 1990s All-Decade Team.
  Fact 0.21: Deion Sanders has an Atlanta Falcons Ring of Honor entry.
  Fact 0.22: Deion Sanders won the Jim Thorpe Award in 1988.
  Fact 0.23: Deion Sanders is a 2-time Unanimous All-American (1987, 1988).
  Fact 0.24: No. 2 is retired by the Florida State Seminoles.
  Fact 0.25: Deion Sanders' career NFL interceptions total 53.
  Fact 0.26: Deion Sanders' career NFL defensive touchdowns total 10.
  Fact 0.27: Deion Sanders' career NFL return touchdowns total 9.
  Fact 0.28: Deion Sanders' career NFL receptions total 60.
  Fact 0.29: Deion Sanders' career NFL receiving yards total 784.
  Fact 0.30: Deion Sanders' career NFL receiving touchdowns total 3.
  Fact 0.31: The page links to player stats at NFL.com.
  Fact 0.32: The page links to player stats at PFR.
  Fact 0.33: The page links to the Pro Football Hall of Fame.
  Fact 0.34: The page links to the College Football Hall of Fame.

Retrieved items:
<item 1>
Deion Sanders
1992 : Kennedy 1993 : R. Woodson 1994 : D. Sanders 1995 : Paup 1996 : Smith 1997 : Stubblefield 1998 : White 1999 : Sapp 2000 : Lewis 2001 : Strahan 2002 :
Brooks 2003 : Lewis 2004 : Reed 2005 : Urlacher 2006 : Taylor 2007 : B. Sanders 2008 : Harrison 2009 : C. Woodson 2010 : Polamalu 2011 : Suggs 2012 : Watt 2013
: Kuechly 2014 : Watt 2015 : Watt 2016 : Mack National Football League NFL 's 1990s All - Decade Team Brett Favre John Elway Barry Sanders Emmitt Smith Terrell
Davis Thurman Thomas Cris Carter Jerry Rice Tim Brown Michael Irvin Shannon Sharpe Ben Coates Willie Roaf Gary Zimmerman Tony Boselli Richmond Webb Bruce
Matthews Randall McDaniel Larry Allen Steve Wisniewski Dermontti Dawson Mark Stepnoski Bruce Smith Reggie White Chris Doleman Neil Smith Cortez Kennedy John
Randle Warren Sapp Bryant Young Kevin Greene Junior
</item 1>

<item 2>
Deion Sanders
Sanders 22 Emmitt Smith 23 Robert Bailey 24 Larry Brown ( MVP ) 25 Scott Case 26 Kevin Smith 27 Greg Tremble 28 Darren Woodson 29 Alundis Brice 31 Brock Marion
36 Dominique Ross 38 David Lang 40 Bill Bates 42 Charlie Williams 43 Greg Briggs 47 Clayton Holmes 48 Daryl Johnston 52 Jim Schwantz 53 Ray Donaldson 54 Darryl
Hardy 54 Anthony Fieldings 55 Robert Jones 56 Reggie Barnes 58 Dixon Edwards 59 Darrin Smith 60 Derek Kennard 61 Nate Newton 65 Ron Stone 67 Russell Maryland 68
Michael Batiste 69 George Hegamin 70 Dale Hellestrae 71 Mark Tuinei 73 Larry Allen 78 Leon Lett 79 Erik Williams 81 Ed Hervey 82 Cory Fleming 83 Kendell Watkins
84 Jay Novacek 85 Kevin Williams 86 Eric Bjornson 87 Billy Davis 88 Michael Irvin 90 Oscar Sturgis 91 Darren Benson 92 Tony Tolbert 94 Charles Haley 95 Chad
Hennings 96 Shante Carver 98 Godfrey Myles 99 Hurvin McCormack Head
</item 2>

<item 3>
Deion Sanders
White Re . White Willis Youngblood Linebackers Bednarik Bo . Bell Brooks Buoniconti Butkus Carson Connor George K. Greene Ham Hanburger Hendricks Huff Jackson
Lambert Lanier Nitschke Richter Robinson Schmidt Seau Singletary L. Taylor D. Thomas Tippett Wilcox Defensive backs Adderley Barney Blount W. Brown Butler
Christiansen Easley Green Haynes Houston J. Johnson Krause Lane Lary LeBeau Lott Renfro D. Sanders E. Thomas Tunnell Wehrli Williams L. Wilson Wood Woodson
Placekickers & punters Andersen Groza Guy Stenerud Coaches G. Allen P. Brown Chamberlin Conzelman Dungy Ewbank Flaherty Gibbs Gillman Grant Halas Lambeau Landry
Levy Lombardi Madden Neale Noll Owen Parcells Shula Stram Walsh Contributors Be .
</item 3>

<item 4>
Deion Sanders
state ) Dallas Cowboys players National Conference Pro Bowl players National Football League announcers Pro Football Hall of Fame inductees San Francisco 49ers
players Washington Redskins players Gulf Coast Yankees players Fort Lauderdale Yankees players Columbus Clippers players Albany - Colonie Yankees players
Richmond Braves players Chattanooga Lookouts players Louisville RiverBats players Syracuse SkyChiefs players Major League Baseball center fielders Major League
Baseball left fielders Atlanta Braves players Cincinnati Reds players New York Yankees players San Francisco Giants players Baseball players from Florida
African - American baseball players Florida State Seminoles baseball players Florida State Seminoles football players College Football Hall of Fame inductees
Sportspeople from Fort Myers , Florida Sportspeople from Atlanta Players of American football from Georgia ( U.S.
</item 4>

<item 5>
Deion Sanders
1996 -- 1999 ) NFL Defensive Player of the Year ( 1994 ) NFL 1990s All - Decade Team Atlanta Falcons Ring of Honor Jim Thorpe Award ( 1988 ) 2 × Unanimous All -
American ( 1987 , 1988 ) Florida State Seminoles No. 2 retired Career NFL statistics Interceptions : 53 Defensive touchdowns : 10 Return touchdowns : 9
Receptions : 60 Receiving yards : 784 Receiving touchdowns : 3 Player stats at NFL.com Player stats at PFR Pro Football Hall of Fame College Football Hall of
Fame Deion Luywnn Sanders Sr. ( / ˈdiːɒn / ; born August 9 , 1967 ) , nicknamed Primetime , is a former American football and baseball player who works as an
analyst for CBS Sports and the NFL Network . He was inducted into the Pro Football Hall of Fame in 2011 . Sanders played football primarily at cornerback , but
also as a kick returner , punt returner and occasionally wide receiver .
</item 5>

<item 6>
Deion Sanders
Deion Sanders - wikipedia Deion Sanders Jump to : navigation , search Deion Sanders Sanders in 2011 No. 21 , 37 Position : Cornerback Date of birth : ( 1967 -
08 - 09 ) August 9 , 1967 ( age 50 ) Place of birth : Fort Myers , Florida Height : 6 ft 1 in ( 1.85 m ) Weight : 198 lb ( 90 kg ) Career information High
school : North Fort Myers ( FL ) College : Florida State NFL Draft : 1989 / Round : 1 / Pick : 5 Career history Atlanta Falcons ( 1989 -- 1993 ) San Francisco
49ers ( 1994 ) Dallas Cowboys ( 1995 -- 1999 ) Washington Redskins ( 2000 ) Baltimore Ravens ( 2004 -- 2005 ) Career highlights and awards 2 × Super Bowl
champion ( XXIX , XXX ) 8 × Pro Bowl ( 1991 -- 1994 , 1996 -- 1999 ) 8 × First - team All - Pro ( 1991 -- 1994 ,
</item 6>

<item 7>
Deion Sanders
Miller Bruce Sanders Collins Broussard Pickens Pritchard Whitfield T. Smith Kennedy Bush Booker Brooking Kerney Vick Duckett Hall Jenkins White Anderson Ryan
Baker Jerry Weatherspoon Jones Trufant Matthews Beasley Neal McKinley Atlanta Falcons 1989 NFL draft selections Deion Sanders Shawn Collins Ralph Norwood Keith
Jones Troy Sadowski Undra Johnson Paul Singer Chris Dunn Greg Paterra Tony Bowick San Francisco 49ers Super Bowl XXIX champions 4 Doug Brien 8 Steve Young ( MVP
) 10 Klaus Wilmsmeyer 14 Bill Musgrave 18 Elvis Grbac 20 Derek Loville 21 Deion Sanders 22 Tyronne Drakeford 25 Eric Davis 27 Adam Walker 28 Dana Hall 32 Ricky
Watters 33 Dedrick Dodge 35 Dexter Carter 36 Merton Hanks 40 William Floyd 41 Toi Cook 43 Marc Logan 45 Adrian Hardy 46 Tim McDonald 50 Gary Plummer 51 Ken
Norton Jr . 53 Tony Peterson 54 Lee Woodall 55 Kevin Mitchell 57 Rickey Jackson 58 Todd Kelly 61 Jesse Sapolu 63 Derrick Deese 64 Ralph Tamm 65 Harry Boatswain
66 Bart
</item 7>

<item 8>
Deion Sanders
Sanders also occasionally lined up with his team 's offense . During the 1996 season , Sanders skipped the baseball season , concentrating on football , and
attended the first NFL training camp of his career to better familiarize himself with the nuances of the wide receiver position . He became only the second two
- way starter ( after the Cardinals ' Roy Green ) in the NFL since Chuck Bednarik for the first half of the season due . Sanders is the only man to play in both
a Super Bowl and a World Series , to hit an MLB home run and score an NFL touchdown in the same week , and to have both a reception and an interception in the
Super Bowl . He is one of two players to score an NFL touchdown six different ways . During his career , Sanders intercepted 53 passes for 1,331 yards ( a 25.1
yards per return average ) , recovered four fumbles for 15 yards , returned 155 kickoffs for 3,523 yards , gained 2,199 yards on 212 punt returns , and caught
60 passes for 784 yards .
</item 8>

<item 9>
Deion Sanders
Emtman DT Randy White OLB Hugh Green OLB Lawrence Taylor MLB Mike Singletary CB Deion Sanders CB Jack Tatum SS Kenny Easley FS Ronnie Lott Special Teams P Ray
Guy PK Tony Franklin KR Johnny Rodgers 1989 NFL draft first - round selections Troy Aikman Tony Mandarich Barry Sanders Derrick Thomas Deion Sanders Broderick
Thomas Tim Worley Burt Grossman Sammie Smith Eric Hill Donnell Woolford Trace Armstrong Eric Metcalf Jeff Lageman Andy Heck Hart Lee Dykes Joe Wolf Brian
Williams Wayne Martin Steve Atwater Bill Hawkins Andre Rison David Williams Tom Ricketts Louis Oliver Cleveland Gary Shawn Collins Keith DeLong Atlanta Falcons
first - round draft picks Nobis Johnson Humphrey Kunz Small Profit Ellis Bartkowski Bean Bryant Faumuina Kenn D. Smith J. Miller Butler Riggs Pitts Bryan Fralic
Casillas Green C. Miller Bruce Sanders Collins Broussard Pickens Pritchard Whitfield T.
</item 9>

<item 10>
Deion Sanders
On February 5 , 2011 , Sanders was announced as a Pro Football Hall of Fame inductee in his first year of eligibility . On May 17 , 2011 , Sanders was announced
as a College Football Hall of Fame inductee . On August 6 , 2011 , Sanders was inducted into the Pro Football Hall of Fame . Sanders also had a rushing TD in
the playoffs ( against the Philadelphia Eagles in January 1996 ) . This makes him ( including post season ) one of only two players in NFL history ( Bill Dudley
being the other ) to score a touchdown six different ways ( interception return , punt return , kickoff return , receiving , rushing , and a fumble recovery ) .
On February 6 , 2011 , at Super Bowl XLV in Arlington , Texas , Sanders performed the pre-game coin toss . Sanders did not attend classes or take final exams
during the fall semester of his senior year at Florida State , yet played in the Sugar Bowl against Auburn . This caused the Florida State Legislature to create
the ' Deion Sanders rule ' , whereby a football athlete at any state university could not play in a bowl game if he failed to successfully complete the previous
semester .
</item 10>

<item 11>
Deion Sanders
He played in the National Football League ( NFL ) for the Atlanta Falcons , the San Francisco 49ers , the Dallas Cowboys , the Washington Redskins and the
Baltimore Ravens , winning the Super Bowl with both the 49ers and the Cowboys . An outfielder in baseball , he played professionally for the New York Yankees ,
the Atlanta Braves , the Cincinnati Reds and the San Francisco Giants , and participated in the 1992 World Series with the Braves . He attended Florida State
University , where he was recognized as a two - time All - American in football , and also played baseball and ran track . Sanders founded the Prime Prep
Academy charter school in 2012 and has coached at the school . The school was closed January 30 , 2015 , due to financial insolvency . In 2014 , he debuted his
new show , the Deion Family Playbook .
</item 11>

<item 12>
Deion Sanders
1988 : Sanders 1989 : Carrier 1990 : Lewis 1991 : Buckley 1992 : Figures 1993 : Langham 1994 : Hudson 1995 : Myers 1996 : Wright 1997 : Woodson 1998 : Winfield
1999 : Carter 2000 : Fletcher 2001 : Williams 2002 : Newman 2003 : Strait 2004 : Rogers 2005 : Huff 2006 : Ross 2007 : Cason 2008 : Jenkins 2009 : Berry 2010 :
Peterson 2011 : Claiborne 2012 : Banks 2013 : Dennard 2014 : Holliman 2015 : King 2016 : Jackson FWAA 1969 -- 1994 Quarter - century All - America Team Offense
: QB John Elway RB Tony Dorsett RB Herschel Walker WR Jerry Rice WR Anthony Carter TE Keith Jackson G John Hannah G Dean Steinkuhler T Jerry Sisemore T Bill
Fralic C Dave Rimington Defense : DE Jack Youngblood DE Lee Roy Selmon DT Steve Emtman DT Randy White OLB Hugh Green OLB Lawrence Taylor MLB Mike Singletary CB
</item 12>

<item 13>
Deion Sanders
Sanders amassed 7,838 all - purpose yards and scored 22 touchdowns : nine interception returns , six punt returns , three kickoff returns , three receiving ,
and one fumble recovery . His 19 defensive and return touchdowns was an NFL record ( now held by Devin Hester ) . In the postseason , Sanders added 5 more
interceptions , as well as 3 receptions for 95 yards , 4 carries for 39 yards , and two touchdowns ( one rushing and one receiving ) . He was selected to eight
Pro Bowls and won the NFL Defensive Player of the Year Award in 1994 . College Football News named Sanders # 8 in its list of 100 Greatest College Football
Players of All - Time . The Sporting News named Sanders # 37 in their Top 100 Football Players of the Century released in 1999 . ESPN named Sanders # 74 in its
list of the 100 Great Athletes of the Century released in 1999 . NFL.com named Sanders # 34 on NFL 's Top 100 list released in late 2010 On November 11 , 2010 ,
Sanders was inducted into the Atlanta Falcons ' Ring of Honor .
</item 13>

<item 14>
Deion Sanders
In 2014 , he debuted his new show , the Deion Family Playbook . Contents ( hide ) 1 Early life 1.1 High school 1.2 College career 2 Professional baseball career
3 Professional football career 3.1 Draft and Atlanta Falcons 3.2 San Francisco 49ers 3.3 Dallas Cowboys 3.4 Washington Redskins 3.5 Baltimore Ravens 4 Legacy 5
Media appearances and pop culture fame 6 Other business and entertainment ventures 7 Discography 8 Personal life 9 See also 10 References 11 External links
Early life ( edit ) High school ( edit ) Sanders was born in Fort Myers , Florida . He attended North Fort Myers High School in North Fort Myers , and was a
letterman and All - State honoree in football , basketball and baseball . In 1985 , Sanders was named to the Florida High School Association All - Century Team
which selected the top 33 players in the 100 - year history of high school football in the state . The Kansas City Royals selected Sanders out of North Fort
Myers High School in the sixth round of the 1985 Major League Baseball draft . He did not sign with the Royals .
</item 14>

<item 15>
Deion Sanders
NFL . National Football League . Retrieved 28 January 2017 . Jump up ^ `` Deion Sanders HOF Speech '' . Video Entry . Retrieved October 19 , 2011 . Jump up ^
Kallestad , Brent . `` Deion Changes the Rules Again : Pro football : This time , however , it 's for better education of athletes with new standards in Florida
. '' . Los Angeles Times . Retrieved 29 January 2017 . Jump up ^ Trex , Ethan . `` Two Rules Named After Deion Sanders '' . mental_floss . Mental Floss , Inc .
Retrieved 29 January 2017 . Jump up ^ `` NFL Videos : 2011 HOF : Deion Sanders '' . Nfl.com . August 6 , 2011 . Retrieved August 16 , 2012 . Jump up ^ Frohman ,
Jimmy . `` 11 Most Awesome NFL Player Nicknames '' . Phactual . Phactual , LLC . Retrieved 24 January 2017 . Jump up ^ `` CES ProNews Flashes ! '' .
</item 15>

<item 16>
Deion Sanders
After getting into a scuffle with his former Falcon teammate Andre Rison , Sanders intercepted a pass from quarterback Jeff George and returned it 93 yards
while mockingly staring down the entire Falcons sideline before high - stepping into the end zone . Sanders was later voted the 1994 NFL Defensive Player of the
Year and recorded an interception in the 49ers 49 -- 26 victory over the San Diego Chargers in Super Bowl XXIX , earning him his first championship ring .
Dallas Cowboys ( edit ) Following his successful season with the 49ers , Sanders , along with his agent Eugene Parker , courted numerous teams in need of a
cornerback . The several teams in the `` Deion Sweepstakes '' , as it was called by the media , were the Philadelphia Eagles , Oakland Raiders , Miami Dolphins
, New Orleans Saints , San Francisco 49ers and the Dallas Cowboys , who had lost their starting cornerback Kevin Smith to injury for the rest of the season .
</item 16>

<item 17>
Deion Sanders
Chris Doleman Neil Smith Cortez Kennedy John Randle Warren Sapp Bryant Young Kevin Greene Junior Seau Derrick Thomas Cornelius Bennett Hardy Nickerson Levon
Kirkland Deion Sanders Rod Woodson Darrell Green Aeneas Williams Steve Atwater LeRoy Butler Carnell Lake Ronnie Lott Darren Bennett Sean Landeta Morten Andersen
Gary Anderson Mel Gray Michael Bates Bill Parcells Marv Levy NFL Network On - air talent Current Kay Adams Brian Baldinger Judy Battista Brian Billick Tiffany
Blackmon Kyle Brandt Albert Breer Bucky Brooks Nate Burleson Charley Casserly Erin Coscarelli Stacey Dales Dave Dameshek Charles Davis Terrell Davis Jamie Dukes
Rich Eisen Heath Evans Michael Fabiano Marshall Faulk Alex Flanagan Jay Glazer Rebecca Haarlow Scott Hanson Elliot Harrison Michael Irvin Daniel Jeremiah
Kimberly Jones Aditi Kinkhabwala Andrea Kremer Rhett Lewis Steve Mariucci Mike Mayock Willie McGinest Randy Moss Adam Rank Ian Rapoport Lindsay Rhodes Deion
Sanders Peter Schrager Sterling Sharpe Andrew Siciliano Jane Slater Jason Smith Matt Smith Melissa Stark Amber Theoharis Kurt Warner Solomon Wilcots Ari Wolfe
Cole Wright Steve Wyche Former Jennifer Allen Marcus Allen Bobby Beathard Michelle
</item 17>

<item 18>
Deion Sanders
In 1995 , he signed with the Dallas Cowboys for a minimum yearly base salary and a nearly $13 million signing bonus in an attempt to circumvent the NFL 's
salary cap . This caused the NFL to institute its own ' Deion Sanders rule ' whereby a prorated portion of a player 's signing bonus counted against the salary
cap . Media appearances and pop culture Fame ( edit ) See also : Leon Sandcastle Sanders became known for sporting a `` do - rag '' or bandana and for his high
- stepping into the end zone followed by his touchdown dance celebrations . At the end of his Hall of Fame speech , he put a bandana on his bust . His `` Prime
Time '' nickname was given to him by a friend and high - school teammate , Florida Gators defensive back Richard Fain . The two played pickup basketball games
together during the prime time television hour , and Sanders ' athletic display during those games earned him the nickname . His other nickname is `` Neon Deion
'' . Following his first Super Bowl victory with the San Francisco 49ers , Sanders hosted Saturday Night Live , broadcast on February 18 , 1995 .
</item 18>

<item 19>
Deion Sanders
Cantey Charley Casserly Irv Cross Randy Cross Mike Ditka Phyllis George Jerry Glanville Tony Gonzalez Greg Gumbel Craig James Brent Jones Jayne Kennedy Michael
Lombardi Dan Marino Will McDonough Brent Musburger Jim Nantz Pat O'Brien Bart Scott George Seifert Shannon Sharpe Jimmy `` The Greek '' Snyder Lesley Visser CBS
Sports NFL on CBS The NFL Today List of NFL Today personalities Atlanta Falcons Ring of Honor inductees William Andrews Steve Bartkowski Tommy Nobis Deion
Sanders Jessie Tuggle Jeff Van Note Pro Football Hall of Fame Class of 2011 Richard Dent Marshall Faulk Chris Hanburger Les Richter Ed Sabol Deion Sanders
Shannon Sharpe Members of the Pro Football Hall of Fame Quarterbacks Pre-modern era Baugh Clark Conzelman Driscoll Friedman Herber Luckman A. Parker Modern era
Aikman Blanda Bradshaw L. Dawson Elway Favre Fouts Graham Griese Jurgensen J.
</item 19>

<item 20>
Deion Sanders
WR Wendell Davis TE Keith Jackson OL Mark Hutson OL Dave Cadigan OL John Elliott OL Randall McDaniel C Nacho Albergamo Defense DL Daniel Stubbs DL Chad Hennings
DL Tracy Rocker DL Ted Gregory DL John Roper LB Chris Spielman LB Aundray Bruce LB Dante Jones DB Bennie Blades DB Deion Sanders DB Rickey Dixon DB Chuck Cecil
Special teams PK David Treadwell P Tom Tupa 1988 College Football All - America Team consensus selections Offense QB Steve Walsh & Troy Aikman RB Barry Sanders
RB Anthony Thompson RB Tim Worley WR Jason Phillips WR Hart Lee Dykes TE Marv Cook OL Tony Mandarich OL Anthony Phillips OL Mike Utley OL Mark Stepnoski C Jake
Young C John Vitale Defense DL Mark Messner DL Tracy Rocker DL Wayne Martin DL Frank Stams DL Bill Hawkins LB Derrick Thomas LB Broderick Thomas LB Mike
Stonebreaker DB Deion Sanders DB Donnell Woolford DB Louis Oliver DB Darryl Henley Special teams PK Kendall Trainor P Keith English Jim Thorpe Award winners
1986 : Everett 1987 : Blades & Dixon 1988 : Sanders 1989 : Carrier 1990 : Lewis 1991 : Buckley
</item 20>
=== END ITEM id=516e9e0921bd7a89 ===

=== ITEM id=d259164aff780a34 ===
Gold sentences and facts:
Sentence 0: The Night of the Arts (Finnish: "Taiteiden yö" , Swedish: "Konstens natt" ) is an annual event held in several major cities in Finland, in late August.
  Fact 0.0: The Night of the Arts is an annual event.
  Fact 0.1: The Night of the Arts is known in Finnish as 'Taiteiden yö'.
  Fact 0.2: The Night of the Arts is known in Swedish as 'Konstens natt'.
  Fact 0.3: The Night of the Arts is held in several major cities in Finland.
  Fact 0.4: The Night of the Arts is held in late August.
Sentence 1:  It is one of many White Night festivals held worldwide.
  Fact 1.0: The Night of the Arts is one of many White Night festivals.
  Fact 1.1: White Night festivals are held worldwide.
Sentence 2: The White Nights are a kind of all-night arts festival held in many cities in the summer.
  Fact 2.0: The White Nights are a kind of all-night arts festival.
  Fact 2.1: The White Nights festival is held in many cities.
  Fact 2.2: The White Nights festival is held in the summer.
Sentence 3:  The "white nights" is the name given in areas of high latitude to the weeks around the summer solstice in June during which sunsets are late, sunrises are early and darkness is never complete.
  Fact 3.0: 'White nights' is the name given in areas of high latitude to the weeks around the summer solstice in June.
  Fact 3.1: During white nights, sunsets are late.
  Fact 3.2: During white nights, sunrises are early.
  Fact 3.3: During white nights, darkness is never complete.

Retrieved items:
<item 1>
Graph query row:
connected_entities: ['Night of the Arts', 'White Night festivals']
relationships: ['PART_OF']
</item 1>

<item 2>
Kerala School Kalolsavam
School Arts Festival of Kerala (Malayalam: കേരള സ്കൂൾ കലോത്സവം) is an annual event conducted by the state government of Kerala, featuring several art
competitions for high school and higher secondary school students of Kerala.

 The festival was started in 1956, and till 2008, it was called as "Kerala State School Youth Festival".

 The participants are students from classes 8th to 12th.

 Winners from different revenue districts for a particular event will be competing in state level competition.

 The event is usually conducted in December–January months of a year and is considered to be the biggest cultural event of Asia.

 57th edition of Kerala School Kalolsavam 2017 is scheduled for January 16 to 22 at Kannur.
</item 2>

<item 3>
Artscape (festival)
Artscape is an annual art festival held in the Mount Royal neighborhood of Baltimore, Maryland in July.

 Since its first annual event in 1982, it has become the largest free arts festival in America.

 It has boasted acts such as Ray Charles, Aretha Franklin, and Matisyahu in the past, attracting over 350,000 people from the city, and surrounding areas.

 Film programming during Artscape is provided by Maryland Film Festival.

 There are artists in a variety of visual and performing media.

 Events are free and open to the public.
</item 3>

<item 4>
Essence Music Festival
The Essence Festival, known as "the party with a purpose", is an annual music festival which started in 1995 as a one-time event to celebrate the 25th
anniversary of "Essence", a magazine aimed primarily towards African-American women.

 It is the largest event celebrating African-American culture and music in the United States.

 Locally referred to as the Essence Fest, it has been held in New Orleans, Louisiana every year since 1994 except for 2006, when it was held in Houston, Texas
due to Hurricane Katrina's effect on New Orleans.

 It also held in Durban, KwaZulu-Natal in 2016.

 It features artists simultaneously performing on a main stage as well as four standing-room only superlounge stages.
</item 4>

<item 5>
White Night festivals
The White Nights are a kind of all-night arts festival held in many cities in the summer.

 The original festival is the White Nights Festival held in Saint Petersburg, Russia.

 The "white nights" is the name given in areas of high latitude to the weeks around the summer solstice in June during which sunsets are late, sunrises are
early and darkness is never complete.

 In Saint Petersburg, the Sun does not set until after 10 p.m., and the twilight lasts almost all night.
</item 5>

<item 6>
Flip Animation Festival
FLIP is an animation festival primarily hosted by the Light House Media Centre in Wolverhampton, UK.

 It is one of two festivals hosted by Light House, the other of which is Deaffest.

 Official literature for the festival says that FLIP occurs annually at the beginning of November and attracts submissions from more than 30 countries world
wide.

 As well as screening the selected open submissions, FLIP also consists of special screenings, talks from professionals within the animation world, workshops,
industry panels, portfolio reviews and competitions.

 The festival was set up, managed and programmed by Peter McLuskie between 2004 and 2011.

 It grew out of the 'Animation Forum', also based at Light House and which was later rebranded as Animation Forum West Midlands and found a home at Birmingham
City University.

 In 2009 the festival was awarded a Black Country Tourism Award for Event of the Year.
</item 6>

<item 7>
Scandinavian folklore
Scandinavian folklore or Nordic folklore is the folklore of Norway, Sweden, Finland, Denmark, Iceland and the Faroe Islands.
</item 7>

<item 8>
Satumaa
"Satumaa" (roughly, in English "The Fabled Land" or "The Fairytale Land") is the quintessential Finnish tango.

 It was written by Unto Mononen, and published in 1955.

 The most famous recording is probably the one made by Reijo Taipale in 1962.

 The lyrics tell a story of a distant land beyond the sea — a happy paradise — however, the narrator can only reach it in his thoughts.

 The song has been recorded countless times, mainly by male Finnish tango singers.
</item 8>

<item 9>
Night of the Arts
The Night of the Arts (Finnish: "Taiteiden yö" , Swedish: "Konstens natt" ) is an annual event held in several major cities in Finland, in late August.

 It is one of many White Night festivals held worldwide.
</item 9>

<item 10>
Great Northern Arts Festival
The Great Northern Arts Festival is held each year in Inuvik, Northwest Territories.

 Lasting approximately ten days, it is an annual event held each summer.

 It was established in 1989 by Sharlene Alexander and Sue Rose.

 While the festival's mandate is to serve Northern artists and craftspeople, artists from around the world also attend.

 The festival is designed as a venue for artists to see each other's work and to experiment with new applications.

 It includes arts of all types, such as fiber art and Music of the Northwest Territories.

 Artists partake in demonstrations, masterclasses, seminars, and workshops.

 The festival's gallery offers pieces for sale.

 There are cultural presentations each evening which include concerts, dance, fashion, music, and storytelling.

 Media coverage brings festival highlights to viewing audiences.
</item 10>

<item 11>
2015 European Athletics Junior Championships
The 2015 European Athletics Junior Championships were the 23rd edition of the biennial European U20 athletics championships.

 They were held in Eskilstuna, Sweden from 16 July to 19 July.
</item 11>

<item 12>
Merrie Monarch Festival
The Merrie Monarch Festival is a week-long cultural festival that takes place annually in Hilo, Hawaii during the week after Easter.

 It honors King David Kalākaua, who was called the "Merrie Monarch" for his patronage of the arts and is credited with restoring many Hawaiian cultural
traditions during his reign, including the hula.

 Many "hālau hula" (schools), including some from the U.S. mainland and some international performers, attend the festival each year to participate in
exhibitions and competitions.

 The festival has received worldwide attention and is considered the most prestigious of all hula contests.
</item 12>

<item 13>
Lubbock Arts Festival
The Lubbock Arts Festival is an annual arts festival held in April at the Lubbock Memorial Civic Center in Lubbock, Texas.

 The festival is the largest fine arts and crafts show in West Texas.

 Since its establishment in 1978, the Lubbock Arts Festival focuses on visual, performing, culinary, and children’s art.

 The 2013 Lubbock Arts Festival drew a record attendance of over 30,000.

 In 2014, the Silent Wings Museum participated in the festival.
</item 13>

<item 14>
Women's Nordic Football Championship
Women's Nordic Football Championship was an international football competition contested by the women's national football teams of the Nordic countries.

 The tournament was held annually between 1974 and 1982.

 Finland, Denmark and Sweden competed from the start, Norway joined the tournament in 1978.

 Iceland and Faroe Islands did not take part at the competition.
</item 14>

<item 15>
Joulupöytä
Joulupöytä (translated "Yule table") is the traditional assortment of foods served at Christmas in Finland, similar to the Swedish julbord.

 It contains many different dishes, most of them typical for the season.

 The main dish is usually a large Christmas ham, which is eaten with mustard or bread along with the other dishes.

 Fish is also served (often lutefisk and gravlax), and the ham is served with "laatikko"s, casseroles made with swede, potato and carrot, occasionally liver.

 The traditional Christmas beverage is either alcoholic or non-alcoholic mulled wine ("glögi" in Finnish).
</item 15>

<item 16>
Tanglewood Music and Arts Festival
Tanglewood Music and Arts Festival is an annual two-day music, comedy and arts event held within the grounds of Narrow Water Castle, County Down, Northern
Ireland.

 The festival, founded in 2011, has attracted significant attention both within the local area and around Northern Ireland with buses coming from as far as
Belfast to the event.

 For the 2011 and 2012 festivals Tanglewood was held on one day; however for 2013 it has expanded into a two-day camping festival.
</item 16>

<item 17>
Offshore Festival
The Offshore Festival was a camp-out rock and alternative music festival held during Easter at a farm near Torquay, Victoria, Australia from the late 1990s to
2001.

 It was run by the same organisers as the Falls Festival, held at nearby Lorne on New Year's Eve.

 It interlinked with the Rip Curl Pro surfing event, held at nearby Bells Beach, and festival ticketholders had free admission to the surfing event.
</item 17>

<item 18>
Green Man Festival
Green Man is an independent music and arts festival held annually in mid-August in the Brecon Beacons, Wales since 2003.

 It has evolved into a 20,000 capacity 4-day event, showcasing predominantly live music (in particular alternative, indie, rock, folk, dance and americana),
with additional events showcasing literature, film, comedy, theatre and poetry.

 2015 saw 1,500 multi-arts acts perform across 17 stages.

 The festival site is divided into 10 areas, each offering a unique festival experience.

 Ceilidhs, all-night bonfires and secret gigs all add to the festival's unique identity.
</item 18>

<item 19>
Hellfest (American music festival)
Hellfest was an American hardcore punk festival.

 Named for the intense summer heat at the show, the festival originally began featuring hardcore bands before crossing into several genres later on.

 Hellfest was known for its fan-friendly atmosphere, (including a lack of barriers, providing easy access to the stage for stage diving) and for its high
social-awareness, focusing on such causes as animal rights, with many attendees following the straight edge and/or vegan lifestyle.

 It continued as an annual event until it was cancelled in 2005.

 After its cancellation less than thirty-six hours before doors were scheduled to open on the festival's ninth year, some fans, unhappy with the inadequate
processing of refunds, filed small claims court lawsuits against promoter Keith Allen.
</item 19>

<item 20>
Late Night Final
Late Night Final is the second studio album (and first full-length album after the mini-album "Richard Hawley" released six months earlier) from musician
Richard Hawley, released in the UK in October 2001 by Setanta Records.

 Named after the cry of vendors selling the "Sheffield Star" evening newspaper on the streets of his home city, it was released to positive reviews.

 A single, "Baby, You're My Light" was released from the album in February 2002, reaching #81 in the UK singles chart.
</item 20>
=== END ITEM id=d259164aff780a34 ===
