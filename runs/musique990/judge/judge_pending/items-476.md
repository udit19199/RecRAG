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

=== ITEM id=89de7c7583b98dc1 ===
Gold sentences and facts:
Sentence 0: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love Letter", "Una fuga nel 1700"; and "The Dockside of San Marco". He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of the People".
  Fact 0.0: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice.
  Fact 0.1: In 1873, he exhibited in Venice 'Né sposo né figlio' and 'Scena famigliare'.
  Fact 0.2: In 1877 at Paris, he exhibited 'Les saltimbanques' and 'Les pingeons de Saint Marc'.
  Fact 0.3: He was active as a painter in Venice.
  Fact 0.4: Among his watercolors are 'Le rondini', exhibited in 1880 at Turin.
  Fact 0.5: Among his watercolors is 'Una calle', exhibited at the 1891 Mostra Triennale of the Brera Academy.
  Fact 0.6: In 1881 at Milan, he displayed the paintings 'Mercante di ventagli', 'At the Predica', 'Half-figure of a Girl', and 'Popolana'.
  Fact 0.7: In 1883 in Rome, he exhibited 'The Lovers'.
  Fact 0.8: He painted 'Love Letter', 'Una fuga nel 1700', and 'The Dockside of San Marco'.
  Fact 0.9: He sent to Paris in 1877-1878 the paintings 'Pigeons of St Mark', 'El-Mazrama' (Mouchoir of the Sultan), 'Los Saltimbanques', and 'A venetian - A Daughter of the People'.
Sentence 1: The Merchant of Venice is a 16th - century play by William Shakespeare in which a merchant in Venice must default on a large loan provided by an abused Jewish moneylender. It is believed to have been written between 1596 and 1599. Though classified as a comedy in the First Folio and sharing certain aspects with Shakespeare's other romantic comedies, the play is perhaps most remembered for its dramatic scenes, and it is best known for Shylock and the famous ``Hath not a Jew eyes? ''speech. Also notable is Portia's speech about`` the quality of mercy''. Critic Harold Bloom listed it among Shakespeare's great comedies.
  Fact 1.0: The Merchant of Venice is a 16th-century play by William Shakespeare.
  Fact 1.1: In The Merchant of Venice, a merchant in Venice must default on a large loan provided by an abused Jewish moneylender.
  Fact 1.2: The Merchant of Venice is believed to have been written between 1596 and 1599.
  Fact 1.3: The Merchant of Venice is classified as a comedy in the First Folio.
  Fact 1.4: The Merchant of Venice shares certain aspects with Shakespeare's other romantic comedies.
  Fact 1.5: The Merchant of Venice is perhaps most remembered for its dramatic scenes.
  Fact 1.6: The Merchant of Venice is best known for Shylock and the 'Hath not a Jew eyes?' speech.
  Fact 1.7: The Merchant of Venice includes Portia's speech about 'the quality of mercy'.
  Fact 1.8: Critic Harold Bloom listed The Merchant of Venice among Shakespeare's great comedies.
Sentence 2: Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's strong political activism through the mid-1970s.
  Fact 2.0: Al gran sole carico d'amore ('In the Bright Sunshine Heavy with Love') is an opera designated as an 'azione scenica'.
  Fact 2.1: Al gran sole carico d'amore has music by Luigi Nono.
  Fact 2.2: Al gran sole carico d'amore is based mainly on plays by Bertolt Brecht.
  Fact 2.3: Al gran sole carico d'amore incorporates texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin.
  Fact 2.4: Nono himself and Yuri Lyubimov wrote the libretto of Al gran sole carico d'amore.
  Fact 2.5: Al gran sole carico d'amore premiered at the Teatro alla Scala on 4 April 1975.
  Fact 2.6: The premiere of Al gran sole carico d'amore was conducted by Claudio Abbado.
  Fact 2.7: Lyubimov directed the original production of Al gran sole carico d'amore.
  Fact 2.8: The UK premiere of Al gran sole carico d'amore was at the 32nd Edinburgh Festival in 1978.
  Fact 2.9: In addition to vocal soloists, chorus and orchestra, Al gran sole carico d'amore incorporates taped sounds.
  Fact 2.10: Al gran sole carico d'amore is a product of Nono's strong political activism through the mid-1970s.

Retrieved items:
<item 1>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 1>

<item 2>
The Merchant of Venice
The Merchant of Venice is a 16th - century play by William Shakespeare in which a merchant in Venice must default on a large loan provided by an abused Jewish
moneylender. It is believed to have been written between 1596 and 1599. Though classified as a comedy in the First Folio and sharing certain aspects with
Shakespeare's other romantic comedies, the play is perhaps most remembered for its dramatic scenes, and it is best known for Shylock and the famous ``Hath not a
Jew eyes? ''speech. Also notable is Portia's speech about`` the quality of mercy''. Critic Harold Bloom listed it among Shakespeare's great comedies.
</item 2>

<item 3>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 3>

<item 4>
William Shakespeare
William Shakespeare (/ ˈʃeɪkspɪər /; 26 April 1564 (baptised) -- 23 April 1616) was an English poet, playwright and actor, widely regarded as the greatest
writer in the English language and the world's pre-eminent dramatist. He is often called England's national poet and the ``Bard of Avon ''. His extant works,
including collaborations, consist of approximately 39 plays, 154 sonnets, two long narrative poems and a few other verses, some of uncertain authorship. His
plays have been translated into every major living language and are performed more often than those of any other playwright.
</item 4>

<item 5>
Mezzanotte d'amore
Mezzanotte d'amore (Italian for "Midnight of love") is a 1970 Italian musicarello film directed by Ettore Maria Fizzarotti and starring Al Bano and Romina
Power. It is the sequel of "Il suo nome è Donna Rosa".
</item 5>

<item 6>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 6>

<item 7>
Macbeth
Macbeth (/ məkˈbɛθ /; full title The Tragedy of Macbeth) is a tragedy by William Shakespeare; it is thought to have been first performed in 1606. It dramatises
the damaging physical and psychological effects of political ambition on those who seek power for its own sake. Of all the plays that Shakespeare wrote during
the reign of James I, who was patron of Shakespeare's acting company, Macbeth most clearly reflects the playwright's relationship with his sovereign. It was
first published in the Folio of 1623, possibly from a prompt book, and is Shakespeare's shortest tragedy.
</item 7>

<item 8>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 8>

<item 9>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 9>

<item 10>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 10>
=== END ITEM id=89de7c7583b98dc1 ===

=== ITEM id=15cc12c0a6a1c59c ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01 - 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November 17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008 (2008 - 11 - 14) 7 31 February 20, 2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 - 01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18) November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017 - 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
  Fact 0.0: The season table lists seasons with episode counts, first aired dates, and last aired dates.
  Fact 0.1: One season had 20 episodes, first aired February 21, 2003, and last aired September 26, 2003.
  Fact 0.2: One season had 23 episodes, first aired January 16, 2004, and last aired November 5, 2004.
  Fact 0.3: One season had 23 episodes, first aired February 18, 2005, and last aired November 4, 2005.
  Fact 0.4: One season had 24 episodes, first aired February 17, 2006, and last aired November 17, 2006.
  Fact 0.5: One season had 24 episodes, first aired February 16, 2007, and last aired November 2, 2007.
  Fact 0.6: One season had 27 episodes, first aired January 11, 2008, and last aired November 14, 2008.
  Fact 0.7: One season had 31 episodes, first aired February 20, 2009, and last aired October 16, 2009.
  Fact 0.8: One season had 25 episodes, first aired February 19, 2010, and last aired November 12, 2010.
  Fact 0.9: One season had 35 episodes, first aired January 14, 2011, and last aired November 11, 2011.
  Fact 0.10: One season had 35 episodes, first aired January 13, 2012, and last aired November 16, 2012.
  Fact 0.11: One season had 35 episodes, first aired January 18, 2013, and last aired November 22, 2013.
  Fact 0.12: One season had 35 episodes, first aired January 17, 2014, and last aired November 21, 2014.
  Fact 0.13: One season had 35 episodes, first aired January 9, 2015, and last aired November 20, 2015.
  Fact 0.14: One season had 38 episodes, first aired January 15, 2016, and last aired November 11, 2016.
  Fact 0.15: One season had 35 episodes, first aired January 20, 2017, and last aired November 17, 2017.
  Fact 0.16: One season had TBA episodes, first aired January 19, 2018, with its last airing to be announced (TBA).
Sentence 1: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
  Fact 1.0: The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher.
  Fact 1.1: The New New Rules is the sequel to Bill Maher's 2005 book.
  Fact 1.2: The New New Rules was published in late 2011.
  Fact 1.3: The New New Rules was published by Blue Rider Press.
  Fact 1.4: Blue Rider Press is an imprint of Penguin Books.

Retrieved items:
<item 1>
The New New Rules
The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was
published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
</item 1>

<item 2>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 2>

<item 3>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 3>

<item 4>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 4>

<item 5>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 5>

<item 6>
Normal (New Girl)
Fox subsequently released a set of official rules for the game, which can be summarized ``There are no real rules ''. The characters also played True American
in`` Cooler'', the 15th episode of the second season, in ``Mars Landing '', the 20th episode of the third season and in`` Wedding Eve'' the 21st episode of the
fifth season.
</item 6>

<item 7>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 7>

<item 8>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 8>
=== END ITEM id=15cc12c0a6a1c59c ===

=== ITEM id=9eb43dfaebc6ca82 ===
Gold sentences and facts:
Sentence 0: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 0.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 0.1: Forest Acres had a population of 10,361 at the 2010 census.
  Fact 0.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 1: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 1.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 1.1: WWNQ serves the Columbia, South Carolina market.
  Fact 1.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 1.3: WWNQ broadcasts a country music format.
  Fact 1.4: WWNQ's country format is branded as '94.3 The Dude'.
Sentence 2: Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home to Coker College in Hartsville. Darlington County was named by an act in March 1785.
  Fact 2.0: Darlington County is a county in the U.S. state of South Carolina.
  Fact 2.1: As of 2016, Darlington County's estimated population was 67,234.
  Fact 2.2: Darlington County's county seat is Darlington.
  Fact 2.3: Hartsville is the largest city in Darlington County.
  Fact 2.4: Darlington County is home to Darlington Raceway.
  Fact 2.5: Darlington Raceway hosts the annual NASCAR Southern 500.
  Fact 2.6: Darlington County is home to Coker College in Hartsville.
  Fact 2.7: Darlington County was named by an act in March 1785.
Sentence 3: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 3.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 3.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 3.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 3.3: The cotton gin made short-staple cotton profitable.
  Fact 3.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 3.5: Cotton quickly became South Carolina's major export commodity.
  Fact 3.6: The Piedmont region was developed into cotton plantations.
  Fact 3.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 3.8: Slaves were the primary labor force within Charleston.
  Fact 3.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.

Retrieved items:
<item 1>
Darwin, Northern Territory
Darwin (/ ˈdɑːrwɪn / (listen) DAR - win) is the capital city of the Northern Territory of Australia. Situated on the Timor Sea, Darwin is the largest city in
the sparsely populated Northern Territory, with a population of 142,300. It is the smallest and most northerly of the Australian capital cities, and acts as the
Top End's regional centre.
</item 1>

<item 2>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 2>

<item 3>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 3>

<item 4>
Homewood, South Carolina
Homewood is a small unincorporated community in Horry County, South Carolina, United States, just north of Conway in the northeastern part of the state.
Homewood is located at the junction of South Carolina Highway 319 and U.S. Highway 701. There is an elementary school in the community. Many of the inhabitants
make a living from family farms, growing tobacco, corn, soybeans, and tomatoes.
</item 4>

<item 5>
National Register of Historic Places listings in Darlington County, South Carolina
This is intended to be a complete list of the properties and districts on the National Register of Historic Places in Darlington County, South Carolina, United
States. The locations of National Register properties and districts for which the latitude and longitude coordinates are included below, may be seen in a map.
</item 5>

<item 6>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 6>

<item 7>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 7>

<item 8>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 8>

<item 9>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 9>

<item 10>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 10>

<item 11>
Edisto Beach State Park
Edisto Beach State Park is located on the coast of South Carolina, 50 miles south of Charleston, near the town of Edisto Beach in Colleton County.
</item 11>

<item 12>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 12>

<item 13>
Wade Hampton, South Carolina
Wade Hampton is a census-designated place (CDP) in Greenville County, South Carolina, United States. The population was 20,622 at the 2010 census. It is named
for American Civil War general and South Carolina governor Wade Hampton.
</item 13>

<item 14>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 14>

<item 15>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 15>

<item 16>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 16>

<item 17>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 17>

<item 18>
Charleston, South Carolina
The Charleston-North Charleston-Summerville Metropolitan Statistical Area consists of three counties: Charleston, Berkeley, and Dorchester. As of the 2013 U.S.
Census, the metropolitan statistical area had a total population of 712,239 people. North Charleston is the second-largest city in the Charleston-North
Charleston-Summerville Metropolitan Statistical Area and ranks as the third-largest city in the state; Mount Pleasant and Summerville are the next-largest
cities. These cities combined with other incorporated and unincorporated areas along with the city of Charleston form the Charleston-North Charleston Urban Area
with a population of 548,404 as of 2010. The metropolitan statistical area also includes a separate and much smaller urban area within Berkeley County, Moncks
Corner (with a 2000 population of 9,123).
</item 18>

<item 19>
Charleston, South Carolina
Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the
post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more
easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations,
to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market
workers, and laborers.
</item 19>

<item 20>
Charleston, South Carolina
Founded in 1670 as Charles Town in honor of King Charles II of England, Charleston adopted its present name in 1783. It moved to its present location on Oyster
Point in 1680 from a location on the west bank of the Ashley River known as Albemarle Point. By 1690, Charles Town was the fifth-largest city in North America,
and it remained among the 10 largest cities in the United States through the 1840 census. With a 2010 census population of 120,083  (and a 2014 estimate of
130,113), current trends put Charleston as the fastest-growing municipality in South Carolina. The population of the Charleston metropolitan area, comprising
Berkeley, Charleston, and Dorchester Counties, was counted by the 2014 estimate at 727,689 – the third-largest in the state – and the 78th-largest metropolitan
statistical area in the United States.
</item 20>
=== END ITEM id=9eb43dfaebc6ca82 ===

=== ITEM id=de00449803a42f10 ===
Gold sentences and facts:
Sentence 0: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 0.0: Media in Pristina followed all elections held in Kosova.
  Fact 0.1: Media in Pristina had a great impact on the Kosova local elections of 2013.
  Fact 0.2: In the Kosova local elections of 2013, media dedicated most of their time to political debates, advertisements, and political parties' programs.
Sentence 1: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 1.0: Serbian, pronounced [sr̩̂pskiː], is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 1.1: Serbian is the official language of Serbia.
  Fact 1.2: Serbian is co-official in the territory of Kosovo.
  Fact 1.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 1.4: Serbian is a recognized minority language in Montenegro.
  Fact 1.5: Serbian is spoken by the relative majority of the population in Montenegro.
  Fact 1.6: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 2: Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 – the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a massive celebration.
  Fact 2.0: Every year a 'Brotherhood and Unity' relay race is organized in Montenegro, Macedonia, and Serbia.
  Fact 2.1: The Brotherhood and Unity relay race ends at the House of Flowers in Belgrade on May 25.
  Fact 2.2: The House of Flowers in Belgrade is the final resting place of Tito.
  Fact 2.3: At the same time, runners in Slovenia, Croatia, and Bosnia and Herzegovina set off for Kumrovec.
  Fact 2.4: Kumrovec is Tito's birthplace in northern Croatia.
  Fact 2.5: The relay is a left-over from Yugoslav times.
  Fact 2.6: In Yugoslav times, young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a massive celebration.
Sentence 3: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 3.0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film.
  Fact 3.1: The film Belgrade was directed by Boris Malagurski.
  Fact 3.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 3.3: The documentary film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 3.4: The documentary film Belgrade was aired on Radio Television Serbia on 20 October 2014.

Retrieved items:
<item 1>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 1>

<item 2>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 2>

<item 3>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 3>

<item 4>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 4>

<item 5>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 5>

<item 6>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 6>

<item 7>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 7>

<item 8>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 8>

<item 9>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 9>

<item 10>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 10>

<item 11>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 11>

<item 12>
Southern Europe
There are other language groupings in Southern Europe. Albanian is spoken in Albania, Kosovo, Macedoonia, and parts of Greece. Maltese is a Semitic language
that is the official language of Malta. The Basque language is spoken in the Basque Country, a region in northern Spain and southwestern France.
</item 12>

<item 13>
Silence in Dreamland
Silence in Dreamland () is a 2013 Ecuador drama film directed by Tito Molina. It was selected as the Ecuadorian entry for the Best Foreign Language Film at the
87th Academy Awards, but was not nominated.
</item 13>

<item 14>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 14>

<item 15>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 15>

<item 16>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 16>

<item 17>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 17>

<item 18>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 18>

<item 19>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 19>

<item 20>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 20>
=== END ITEM id=de00449803a42f10 ===
