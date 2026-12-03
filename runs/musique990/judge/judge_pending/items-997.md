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

=== ITEM id=4fee398dbded2225 ===
Gold sentences and facts:
Sentence 0: The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
  Fact 0.0: The capital and seat of the provincial government of North Holland is Haarlem.
  Fact 0.1: The largest city of North Holland is Amsterdam.
  Fact 0.2: Amsterdam is the Netherlands' capital.
  Fact 0.3: The King's Commissioner of North Holland is Johan Remkes.
  Fact 0.4: Johan Remkes has served as King's Commissioner of North Holland since 2010.
  Fact 0.5: North Holland has 51 municipalities.
  Fact 0.6: North Holland has three (including parts of) water boards.
Sentence 1: Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref. Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
  Fact 1.0: Schermer is a former municipality in the Netherlands.
  Fact 1.1: Schermer is in the province of North Holland.
  Fact 1.2: The name Schermer came from 'skir mere'.
  Fact 1.3: 'Skir mere' means 'bright lake'.
  Fact 1.4: Since 2015 Schermer has been a part of Alkmaar.

Retrieved items:
<item 1>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 1>

<item 2>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 2>

<item 3>
Belprahon
Belprahon is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 3>

<item 4>
Schermer
Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref.
Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
</item 4>

<item 5>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 5>

<item 6>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 6>

<item 7>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 7>

<item 8>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 8>

<item 9>
Sleen
Sleen is a village in Drenthe, Netherlands of about 2500 people. Sleen has been inhabited for centuries. Much ancient history can be found in the area,
particularly in the forests (which are planted, though). At birth and during the Republiek der Zeven Verenigde Nederlanden (Republic of the Seven United
Netherlands (1581–1795)). Sleen became the capital of one of the six “dingspels” (administrative areas) of Drenthe. When Drenthe was recognised as a province,
Sleen became a municipality capital, before it merged into the municipality of Coevorden.
</item 9>

<item 10>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 10>
=== END ITEM id=4fee398dbded2225 ===

=== ITEM id=773a76872718d2e2 ===
Gold sentences and facts:
Sentence 0: The Dinosaurs!, American television miniseries produced by WHYY-TV for PBS in 1992, featuring some of the then-modern theories about dinosaurs and how they lived. It aired four episodes from November 22 to November 25, 1992.
  Fact 0.0: The Dinosaurs! is an American television miniseries.
  Fact 0.1: The Dinosaurs! was produced by WHYY-TV for PBS in 1992.
  Fact 0.2: The Dinosaurs! featured some of the then-modern theories about dinosaurs and how they lived.
  Fact 0.3: The Dinosaurs! aired four episodes.
  Fact 0.4: The Dinosaurs! episodes aired from November 22 to November 25, 1992.
Sentence 1: Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but sadness & horrors of one kind & another."
  Fact 1.0: Victoria visited mainland Europe regularly for holidays.
  Fact 1.1: In 1889, during a stay in Biarritz, Victoria became the first reigning monarch from Britain to set foot in Spain.
  Fact 1.2: In 1889, Victoria crossed the border into Spain for a brief visit.
  Fact 1.3: By April 1900, the Boer War was so unpopular in mainland Europe that Victoria's annual trip to France seemed inadvisable.
  Fact 1.4: Instead, in 1900 Victoria went to Ireland for the first time since 1861.
  Fact 1.5: Victoria's 1900 trip to Ireland was in part to acknowledge the contribution of Irish regiments to the South African war.
  Fact 1.6: In July 1900, Victoria's second son Alfred ("Affie") died.
  Fact 1.7: Victoria wrote in her journal: "Oh, God! My poor darling Affie gone too".
  Fact 1.8: Victoria wrote in her journal: "It is a horrible year, nothing but sadness & horrors of one kind & another."
Sentence 2: Jenna - Louise Coleman (born 27 April 1986), professionally known as Jenna Coleman, is an English actress and model. Notable for her work in British television, she is best known for her roles as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009), Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012 -- 2015, 2017) and Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
  Fact 2.0: Jenna-Louise Coleman was born on 27 April 1986.
  Fact 2.1: Jenna-Louise Coleman, professionally known as Jenna Coleman, is an English actress and model.
  Fact 2.2: Jenna Coleman is notable for her work in British television.
  Fact 2.3: Jenna Coleman is best known for her role as Jasmine Thomas in the soap opera Emmerdale (2005–2009).
  Fact 2.4: Jenna Coleman is best known for her role as Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012–2015, 2017).
  Fact 2.5: Jenna Coleman is best known for her role as Queen Victoria in the ITV biographical drama series Victoria (2016–present).

Retrieved items:
<item 1>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 1>

<item 2>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 2>

<item 3>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 3>

<item 4>
The Dinosaurs!
The Dinosaurs!, American television miniseries produced by WHYY-TV for PBS in 1992, featuring some of the then-modern theories about dinosaurs and how they
lived. It aired four episodes from November 22 to November 25, 1992.
</item 4>

<item 5>
Downton Abbey
The series, set in the fictional Yorkshire country estate of Downton Abbey between 1912 and 1926, depicts the lives of the aristocratic Crawley family and their
domestic servants in the post-Edwardian era -- with the great events in history having an effect on their lives and on the British social hierarchy. Events
depicted throughout the series include news of the sinking of the RMS Titanic in the first series; the outbreak of the First World War, the Spanish influenza
pandemic, and the Marconi scandal in the second series; the Irish War of Independence leading to the formation of the Irish Free State in the third series; the
Teapot Dome scandal in the fourth series; and the British general election of 1923, the Jallianwala Bagh massacre, and the Beer Hall Putsch in the fifth series.
The sixth and final series introduces the rise of the working class during the interwar period and hints towards the eventual decline of the British
aristocracy.
</item 5>

<item 6>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 6>

<item 7>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 7>

<item 8>
Dinosaur!
Dinosaur! is a 1985 American television documentary film about dinosaurs. It was first broadcast in the United States on November 5, 1985, on CBS. Directed by
Robert Guenette and written by Steven Paul Mark, "Dinosaur!" was hosted by the American actor Christopher Reeve, who some years before had played the leading
role of "Superman".
</item 8>

<item 9>
When Dinosaurs Roamed America
When Dinosaurs Roamed America (shortened to When Dinosaurs Roamed outside of the U.S.) is a two-hour American television program (produced in the style of a
traditional nature documentary) that first aired on the Discovery Channel on July 15, 2001. The show features the reign of the dinosaurs in America over the
course of more than 160 million years, through five different segments, each with their own variety of flora and fauna. Unlike "Walking with Dinosaurs", the
show's creatures are almost entirely composed of computer-generated imagery, and is also one of the first documentaries to depict dromaeosaurs and
therizinosaurs with nearly full coats of feathers.
</item 9>

<item 10>
Lady Godiva Rides Again
The film is most notable for the presence of actresses who were later to become famous. Diana Dors, who appears as a beauty queen, was later marketed as the
film's star. It also features Joan Collins in her film debut as an uncredited beauty contestant. Ruth Ellis, the last woman to be executed in England, also
appears as an uncredited beauty queen. Ruth, who was four months pregnant at the time, had dyed her hair black and had styled it into a bob.
</item 10>
=== END ITEM id=773a76872718d2e2 ===

=== ITEM id=f61842ad60e81427 ===
Gold sentences and facts:
Sentence 0: Philippe, Duke of Orléans (21 September 1640 – 9 June 1701) was the younger son of Louis XIII of France and his wife, Anne of Austria. His older brother was the famous "Sun King", Louis XIV. Styled Duke of Anjou from birth, Philippe became Duke of Orléans upon the death of his uncle Gaston in 1660. In 1661, Philippe also received the dukedoms of Valois and Chartres. Following Philippe's victory in battle in 1671, Louis XIV added the dukedom of Nemours, the marquisates of Coucy and Folembray, and the countships of Dourdan and Romorantin. During the reign of his brother he was known simply as "Monsieur", the traditional style at the court of France for the younger brother of the king.
  Fact 0.0: Philippe, Duke of Orleans, lived from 21 September 1640 to 9 June 1701.
  Fact 0.1: Philippe was the younger son of Louis XIII of France and his wife, Anne of Austria.
  Fact 0.2: Philippe's older brother was the Sun King, Louis XIV.
  Fact 0.3: Philippe was styled Duke of Anjou from birth.
  Fact 0.4: Philippe became Duke of Orleans upon the death of his uncle Gaston in 1660.
  Fact 0.5: In 1661, Philippe also received the dukedoms of Valois and Chartres.
  Fact 0.6: Following Philippe's victory in battle in 1671, Louis XIV added the dukedom of Nemours.
  Fact 0.7: Following Philippe's victory in battle in 1671, Louis XIV added the marquisates of Coucy and Folembray.
  Fact 0.8: Following Philippe's victory in battle in 1671, Louis XIV added the countships of Dourdan and Romorantin.
  Fact 0.9: During the reign of his brother, Philippe was known simply as Monsieur.
  Fact 0.10: Monsieur was the traditional style at the court of France for the younger brother of the king.
Sentence 1: Leonora Dori Galigaï (19 May 1568 – 8 July 1617) was a French courtier of Italian origin, an influential favourite of the French regent Marie de' Medici, mother of King Louis XIII of France. Galigaï was married to Concino Concini, the later marquis and then marshal d'Ancre, during Marie's reign as Queen Mother and Regent of France.
  Fact 1.0: Leonora Dori Galigai lived from 19 May 1568 to 8 July 1617.
  Fact 1.1: Leonora Dori Galigai was a French courtier of Italian origin.
  Fact 1.2: Leonora Dori Galigai was an influential favourite of the French regent Marie de' Medici.
  Fact 1.3: Marie de' Medici was the mother of King Louis XIII of France.
  Fact 1.4: Leonora Dori Galigai was married to Concino Concini.
  Fact 1.5: Concino Concini was later marquis and then marshal d'Ancre.
  Fact 1.6: The marriage took place during Marie's reign as Queen Mother and Regent of France.

Retrieved items:
<item 1>
François d'Orléans, Prince of Joinville
François-Ferdinand-Philippe-Louis-Marie d'Orléans, prince de Joinville (14 August 1818 – 16 June 1900) was the third son of Louis Philippe, Duke of Orléans,
afterwards king of the French and his wife Marie Amalie of Bourbon-Sicilies. He was an admiral of the French Navy, and a talented artist.
</item 1>

<item 2>
Mercedes of Orléans
Maria de las Mercedes of Orléans (24 June 1860 – 26 June 1878) was Queen of Spain as the first wife of King Alfonso XII. She was born in Madrid, the daughter of
Antoine of Orléans, Duke of Montpensier, and of Infanta Luisa Fernanda of Spain.
</item 2>

<item 3>
Anna of Lorraine
Anna of Lorraine (25 July 1522 – 15 May 1568) was a princess of the House of Lorraine. She was Princess of Orange by her first marriage to René of Châlon, and
Duchess of Aarschot by her second marriage to Philippe II of Croÿ.
</item 3>

<item 4>
Louis Philippe I
He also promoted friendship with Britain and sponsored colonial expansion, notably the French conquest of Algeria. His popularity faded as economic conditions
in France deteriorated in 1847, and he was forced to abdicate after the outbreak of the French Revolution of 1848. He lived out his life in exile in the United
Kingdom. His supporters were known as Orléanists, as opposed to Legitimists who supported the main line of the House of Bourbon.
</item 4>

<item 5>
Louise Élisabeth d'Orléans
Louise Élisabeth d'Orléans was one of the seven daughters of Philippe II, Duke of Orléans, and his wife, Françoise Marie de Bourbon. Her mother was a
legitimised daughter of Louis XIV of France and his mistress, Madame de Montespan. She was known as Élisabeth. As a member of the reigning House of Bourbon,
Élisabeth was a "princesse du sang".
</item 5>

<item 6>
Isabella of Valois, Duchess of Bourbon
Isabella of Valois, Duchess of Bourbon or "Isabella of France" (1313 – 26 July 1383), was a Petit Fille of France, and a daughter of Charles of Valois by his
third wife Mahaut of Châtillon. She was the wife of Peter I, Duke of Bourbon.
</item 6>

<item 7>
Leonora Dori
Leonora Dori Galigaï (19 May 1568 – 8 July 1617) was a French courtier of Italian origin, an influential favourite of the French regent Marie de' Medici, mother
of King Louis XIII of France. Galigaï was married to Concino Concini, the later marquis and then marshal d'Ancre, during Marie's reign as Queen Mother and
Regent of France.
</item 7>

<item 8>
Louis Philippe I
Louis Philippe I (6 October 1773 – 26 August 1850) was King of the French from 1830 to 1848. His father Louis Philippe II, Duke of Orléans had taken the name
"Philippe Égalité" because he initially supported the French Revolution. However, following the deposition and execution of his cousin King Louis XVI, Louis
Philippe fled the country. His father denounced his actions and voted for his death, but was imprisoned and executed that same year. Louis Philippe spent the
next 21 years in exile before returning during the Bourbon Restoration. He was proclaimed king in 1830 after his cousin Charles X was forced to abdicate by the
July Revolution. The reign of Louis Philippe is known as the July Monarchy and was dominated by wealthy industrialists and bankers. He followed conservative
policies, especially under the influence of French statesman François Guizot during the period 1840–48. He also promoted friendship with Britain and sponsored
colonial expansion, notably the French conquest of Algeria.
</item 8>

<item 9>
Marie Anne de Bourbon
Marie Anne de Bourbon, "Légitimée de France" (2 October 1666 – 3 May 1739) was the eldest legitimised daughter ("fille légitimée de France") of King Louis XIV
of France and his mistress Louise de La Vallière. At the age of thirteen, she was married to Louis Armand de Bourbon, Prince of Conti and as such was the
Princess of Conti by marriage. Her father's favourite daughter, Marie Anne was widowed in 1685 aged 19. She never married again and had no children. Following
her mother's retirement to a convent, Marie Anne continued to reside at her father's court and was later her mother's heiress. She later became the Duchess of
La Vallière in her own right.
</item 9>

<item 10>
Philippe I, Duke of Orléans
Philippe, Duke of Orléans (21 September 1640 – 9 June 1701) was the younger son of Louis XIII of France and his wife, Anne of Austria. His older brother was the
famous "Sun King", Louis XIV. Styled Duke of Anjou from birth, Philippe became Duke of Orléans upon the death of his uncle Gaston in 1660. In 1661, Philippe
also received the dukedoms of Valois and Chartres. Following Philippe's victory in battle in 1671, Louis XIV added the dukedom of Nemours, the marquisates of
Coucy and Folembray, and the countships of Dourdan and Romorantin. During the reign of his brother he was known simply as "Monsieur", the traditional style at
the court of France for the younger brother of the king.
</item 10>
=== END ITEM id=f61842ad60e81427 ===

=== ITEM id=ce60298f9eb0f4b0 ===
Gold sentences and facts:
Sentence 0: On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler and Will Arnett.
  Fact 0.0: On Broadway is an independent film.
  Fact 0.1: On Broadway was shot in Boston in May 2006.
  Fact 0.2: On Broadway stars Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler and Will Arnett.
Sentence 1: The Lego Batman Movie is a 2017 3D computer - animated superhero comedy film, produced by Warner Animation Group. It was directed by Chris McKay, and written by Seth Grahame - Smith, Chris McKenna, Erik Sommers, Jared Stern and John Whittington, and produced by Dan Lin, Roy Lee, Phil Lord and Christopher Miller. Based on the Lego Batman toy line, the film is an international co-production of the United States, Australia, and Denmark, and the first spin - off installment of The Lego Movie franchise. The story focuses on the DC Comics character Batman as he attempts to overcome his greatest fear to stop The Joker's latest plan, with Will Arnett reprising his role as Batman for the film, along with Zach Galifianakis, Michael Cera, Rosario Dawson, and Ralph Fiennes.
  Fact 1.0: The Lego Batman Movie is a 2017 3D computer-animated superhero comedy film.
  Fact 1.1: The Lego Batman Movie was produced by Warner Animation Group.
  Fact 1.2: The Lego Batman Movie was directed by Chris McKay.
  Fact 1.3: The Lego Batman Movie was written by Seth Grahame-Smith, Chris McKenna, Erik Sommers, Jared Stern and John Whittington.
  Fact 1.4: The Lego Batman Movie was produced by Dan Lin, Roy Lee, Phil Lord and Christopher Miller.
  Fact 1.5: The Lego Batman Movie is based on the Lego Batman toy line.
  Fact 1.6: The Lego Batman Movie is an international co-production of the United States, Australia, and Denmark.
  Fact 1.7: The Lego Batman Movie is the first spin-off installment of The Lego Movie franchise.
  Fact 1.8: The story of The Lego Batman Movie focuses on the DC Comics character Batman as he attempts to overcome his greatest fear to stop The Joker's latest plan.
  Fact 1.9: Will Arnett reprised his role as Batman for The Lego Batman Movie.
  Fact 1.10: Zach Galifianakis, Michael Cera, Rosario Dawson, and Ralph Fiennes also appear in The Lego Batman Movie.

Retrieved items:
<item 1>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 1>

<item 2>
Joe Chill
In Batman's origin story, Joe Chill is the Gotham City mugger who murders young Bruce Wayne's parents, Dr. Thomas Wayne and Martha Wayne. The murder traumatizes
Bruce, and he swears to avenge their deaths by fighting crime as the vigilante Batman.
</item 2>

<item 3>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 3>

<item 4>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 4>

<item 5>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 5>

<item 6>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 6>

<item 7>
Buzz Lightyear
Tim Allen voiced the character in the Toy Story film series and the Buzz Lightyear movie, while Patrick Warburton provided Buzz's voice for the TV series, and
Pat Fraley voiced him for the video games and the attractions in Disney Parks.
</item 7>

<item 8>
Batman: Arkham City
At a press conference held by Bruce Wayne to declare his opposition to Arkham City, TYGER mercenaries arrest and imprison him in Arkham City. Hugo Strange
discloses his knowledge of Wayne's dual identity as Batman before releasing him into the prison's criminal populace. While Strange prepares to commence
"Protocol 10", Wayne obtains his equipment via airdrop from Alfred Pennyworth, allowing him to become Batman. He first saves Catwoman from being executed by
Two-Face, who hopes to gain respect by murdering her. After Joker attempts to assassinate Catwoman, Batman tracks him to his hideout in the Sionis Steelmill,
believing Joker may know the truth behind Protocol 10.There, Batman learns that the unstable properties of the Titan formula are mutating in Joker's blood,
gradually killing him. Joker captures Batman and performs a blood transfusion on him, infecting him with the same fatal disease. Joker also reveals that Gotham
hospitals have been poisoned with his infected blood. Desperate to save himself and innocent citizens, Batman seeks out Mr. Freeze, who had been developing a
cure but has since been kidnapped by the Penguin.
</item 8>

<item 9>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 9>

<item 10>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 10>

<item 11>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman. Directed by Zack Snyder and
distributed by Warner Bros. Pictures, the film is the second installment in the DC Extended Universe (DCEU) following 2013's Man of Steel. It was written by
Chris Terrio and David S. Goyer, and features an ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane Lane, Laurence
Fishburne, Jeremy Irons, Holly Hunter and Gal Gadot. Batman v Superman: Dawn of Justice is the first live - action film to feature Batman and Superman together,
as well as the first live - action cinematic portrayal of Wonder Woman, Aquaman, Flash and Cyborg. In the film, criminal mastermind Lex Luthor manipulates
Batman into a preemptive battle with Superman, whom Luthor is obsessed with defeating.
</item 11>

<item 12>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 12>

<item 13>
The Lego Batman Movie
The Lego Batman Movie is a 2017 3D computer - animated superhero comedy film, produced by Warner Animation Group. It was directed by Chris McKay, and written by
Seth Grahame - Smith, Chris McKenna, Erik Sommers, Jared Stern and John Whittington, and produced by Dan Lin, Roy Lee, Phil Lord and Christopher Miller. Based
on the Lego Batman toy line, the film is an international co-production of the United States, Australia, and Denmark, and the first spin - off installment of
The Lego Movie franchise. The story focuses on the DC Comics character Batman as he attempts to overcome his greatest fear to stop The Joker's latest plan, with
Will Arnett reprising his role as Batman for the film, along with Zach Galifianakis, Michael Cera, Rosario Dawson, and Ralph Fiennes.
</item 13>

<item 14>
Ant-Man (film)
Hayley Lovitt makes a nonspeaking cameo as Janet van Dyne / Wasp. Tom Kenny provides the voice of a toy rabbit that Scott gives to Cassie.
</item 14>

<item 15>
Batman (Terry McGinnis)
However, as the Justice League Unlimited episode ``Epilogue ''reveals, Terry ultimately grows into full acceptance of his role as Batman, and somewhere along
the line discloses his secret to Dana. Despite knowing his secret, Dana shows to have accepted his double life and is willing to be with him, even if her safety
is threatened. She is also frustrated with the fact that they have been dating for years and have not married. Although it takes him some time to get over his
fears for her safety in the event that his identity is ever compromised, the episode ends with Terry planning to propose to her.
</item 15>

<item 16>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 16>

<item 17>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 17>

<item 18>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 18>

<item 19>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Antonio Banderas as Burger Beard the Pirate Clancy Brown as the voice of
Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill
Fagerbakke as the voice of Patrick Star / Mr. Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr.
Krabs' arch - rival and Karen's husband Jill Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy
Cheeks / The Rodent, a squirrel from Texas Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs,
a teenage whale who is Mr.
</item 19>

<item 20>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 20>

<item 21>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 21>

<item 22>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 22>

<item 23>
Batman
The Dark Knight is the nickname of the superhero Batman who appears in American comic books published by DC Comics. Batman was first referred to by the nickname
in Batman # 1 (Spring 1940), in a story written by Bill Finger.
</item 23>

<item 24>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 24>

<item 25>
The Lego Movie (franchise)
The Lego Movie franchise is a computer - animated adventure - comedy film series based on Lego construction toys. The franchise started with the 2014 film with
the same name, which was directed and written by Phil Lord and Christopher Miller. The film quickly expanded into a franchise, including two spin - off films,
The Lego Batman Movie and The Lego Ninjago Movie, both with 2017 release dates; a sequel and a third spin - off, The Billion Brick Race, scheduled for release
in 2019.
</item 25>

<item 26>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman. It is the follow-up to 2013's Man
of Steel and the second installment in the DC Extended Universe (DCEU). The film is directed by Zack Snyder, written by Chris Terrio and David S. Goyer, and
features an ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane Lane, Laurence Fishburne, Jeremy Irons, Holly Hunter, and
Gal Gadot. Batman v Superman: Dawn of Justice is the first live-action film to feature Batman and Superman together, as well as the first live-action cinematic
portrayal of Wonder Woman. In the film, criminal mastermind Lex Luthor manipulates Batman into a preemptive battle with Superman, whom Luthor is obsessed with.
</item 26>

<item 27>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 27>

<item 28>
The Lego Movie (franchise)
Maryann Garger and Roy Lee The Lego Movie 2: The Second Part February 8, 2019 (2019 - 02 - 08) Mike Mitchell, Trisha Gum (co-director) Phil Lord, Christopher
Miller, & Michelle Morgan Phil Lord & Christopher Miller Dan Lin, Phil Lord, Christopher Miller & Roy Lee The Billion Brick Race 2019 TBA Jason Segel & Jorge
Gutierrez Drew Pearce
</item 28>

<item 29>
Batman Beyond
Batman Beyond (known as Batman of the Future in Latin America, Europe, Asia and Australia) is an American animated television series developed by Bruce Timm,
Paul Dini, and Alan Burnett and produced by Warner Bros. Animation in collaboration with DC Comics as a continuation of the Batman legacy. Depicting a teenaged
Batman in a futuristic Gotham City under the tutelage of an elderly Bruce Wayne, the series began airing on January 10, 1999, and ended its run on December 18,
2002. After 52 episodes spanning three seasons and one direct-to-video , the series was put on hold for the "Justice League" animated series, despite the
network having announced plans for a fourth season.
</item 29>

<item 30>
Harley Quinn Smith
Smith made her acting debut in her father's film Jay and Silent Bob Strike Back, by portraying the elder Smith's usual character, Silent Bob, as a child. In
2004, she had an uncredited cameo as Tracy Colelli in the drama film Jersey Girl and two years later in the comedy film Clerks II. In 2014, she had a small role
in the thriller film Tusk, a role she reprised in 2016's Yoga Hosers. In January 2016, it was announced that Smith will play her father's character's daughter
in the half - hour comedy Hollyweed.
</item 30>

<item 31>
The Lego Movie (franchise)
Film U.S. release date Director (s) Screenwriter (s) Story by Producer (s) The Lego Movie February 7, 2014 (2014 - 02 - 07) Phil Lord & Christopher Miller Dan
Hageman, Kevin Hageman, Phil Lord & Christopher Miller Dan Lin and Roy Lee The Lego Batman Movie February 10, 2017 (2017 - 02 - 10) Chris McKay Seth Grahame -
Smith, Chris McKenna, Erik Sommers, Jared Stern & John Whittington Seth Grahame - Smith Dan Lin, Phil Lord, Christopher Miller and Roy Lee The Lego Ninjago
Movie September 22, 2017 (2017 - 09 - 22) Charlie Bean, Paul Fisher & Bob Logan Bob Logan, Paul Fisher, William Wheeler, Tom Wheeler, Jared Stern & John
Whittington Hilary Winston, Bob Logan, Paul Fisher, William Wheeler, Tom Wheeler, Dan Hageman & Kevin Hageman Dan Lin, Phil Lord, Christopher Miller, Chris
McKay, Maryann Garger and Roy Lee The Lego Movie 2: The Second Part February 8,
</item 31>

<item 32>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 32>

<item 33>
Batman: Under the Red Hood
Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video.
It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne /
Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul,
and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
</item 33>

<item 34>
Mr. Freeze
Mr. Freeze was played by George Sanders, Otto Preminger, and Eli Wallach in the original Batman television series, by Arnold Schwarzenegger in the 1997 film
Batman & Robin, and by Nathan Darrow on the TV series Gotham. He was voiced by Michael Ansara in Batman: The Animated Series, by Clancy Brown in The Batman, and
by Maurice LaMarche in the Batman: Arkham video game franchise. IGN's list of the Top 100 Comic Book Villains of All Time List ranked Mr. Freeze as # 67.
</item 34>

<item 35>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 35>

<item 36>
Batman: Arkham
Set one year after the events of Arkham City, Arkham Knight sees Batman facing Scarecrow along with the mysterious Arkham Knight (and his militia), who have
seized control of Gotham in a plan to destroy Batman, both physically and mentally, as well as the city.
</item 36>

<item 37>
Batman v Superman: Dawn of Justice
Batman v Superman: Dawn of Justice is a 2016 American superhero film featuring the DC Comics characters Batman and Superman. Directed by Zack Snyder, it is the
second installment in the DC Extended Universe (DCEU), following 2013's Man of Steel. It was written by Chris Terrio and David S. Goyer, and features an
ensemble cast that includes Ben Affleck, Henry Cavill, Amy Adams, Jesse Eisenberg, Diane Lane, Laurence Fishburne, Jeremy Irons, Holly Hunter, and Gal Gadot.
Batman v Superman: Dawn of Justice is the first live - action film to feature Batman and Superman together, as well as the first live - action cinematic
portrayal of Wonder Woman. In the film, criminal mastermind Lex Luthor (Eisenberg) manipulates Batman (Affleck) into a preemptive battle with Superman (Cavill),
who Luthor is obsessed with defeating.
</item 37>

<item 38>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 38>

<item 39>
The Lego Batman Movie
The Lego Batman Movie premiered in Dublin, Ireland on January 29, 2017, and was released in the United States on February 10, 2017. Internationally, the film
was released in 3D, RealD 3D, Dolby Cinema, and IMAX 3D and Premium Theaters Cinemark XD, RPX, AMC Prime, Ultrascreen and BigD. The film received positive
reviews from critics, who praised its animation, vocal performances, musical score, visual style and humor and grossed $312 million worldwide.
</item 39>

<item 40>
Jason Mewes
Jason Edward Mewes (born June 12, 1974) is an American television and film actor, film producer and internet radio show host. He has played Jay, the vocal half
of the duo Jay and Silent Bob, in longtime friend Kevin Smith's films.
</item 40>

<item 41>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 41>

<item 42>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 42>

<item 43>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 43>

<item 44>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 44>

<item 45>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 45>

<item 46>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 46>

<item 47>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 47>

<item 48>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 48>

<item 49>
List of Family Guy cast members
Lacey Chabert voiced Meg for the first production season (14 episodes), but, because of a contractual agreement, was never credited. Chabert left the series due
to time constraints with her acting role in Party of Five, as well as schoolwork. Norm Macdonald voiced the character of Death in a second season episode of
Family Guy. He was subsequently replaced by Adam Carolla in all other appearances. Jon Cryer originally voiced Kevin Swanson in his first appearance, before the
role was passed temporarily onto Seth MacFarlane. The character was written out of the series for several years, with Scott Grimes taking over the voice when
the character returned. Fairuza Balk was the original voice of high school bully Connie D'Amico until Lisa Wilhoit took over the character in the third season.
</item 49>

<item 50>
Rachael MacFarlane
Rachael Ann MacFarlane Laudiero (born March 21, 1976) is an American voice actress and singer best known as the voice of character Hayley Smith on the animated
television show American Dad!, which was co-created by her older brother Seth MacFarlane. She also voiced Supreme Leader Numbuh 362 in Codename: Kids Next Door
and Kate Lockwell in Starcraft II.
</item 50>
=== END ITEM id=ce60298f9eb0f4b0 ===

=== ITEM id=390b046eceaaa90d ===
Gold sentences and facts:
Sentence 0: Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore. Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of Portuguese rule.
  Fact 0.0: Islam is the most widely practised religion in Southeast Asia.
  Fact 0.1: Islam numbers approximately 240 million adherents in Southeast Asia, which translates to about 40% of the entire population.
  Fact 0.2: Islam has majorities in Indonesia, Brunei, Malaysia and in Southern Philippines.
  Fact 0.3: Indonesia is the largest and most populated Muslim country around the world.
  Fact 0.4: Countries in Southeast Asia practice many different religions.
  Fact 0.5: Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
  Fact 0.6: Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore.
  Fact 0.7: Christianity is predominant in the Philippines, eastern Indonesia, East Malaysia and East Timor.
  Fact 0.8: The Philippines has the largest Roman Catholic population in Asia.
  Fact 0.9: East Timor is also predominantly Roman Catholic due to a history of Portuguese rule.
Sentence 1: In many countries the rate of suicide is highest in the middle-aged or elderly. The absolute number of suicides however is greatest in those between 15 and 29 years old, due to the number of people in this age group.  Worldwide, the average age of suicide is between age 30 and 49 for both men and women. This means that half of people who died by suicide were approximately age 40 or younger, and half were older.In the United States the suicide death rate is greatest in Caucasian men older than 80 years, even though younger people more frequently attempt suicide. It is the second most common cause of death in adolescents and in young males is second only to accidental death. In young males in the developed world, it is the cause of nearly 30% of mortality. In the developing world rates are similar, but it makes up a smaller proportion of overall deaths due to higher rates of death from other types of trauma. In South-East Asia, in contrast to other areas of the world, deaths from suicide occur at a greater rate in young females than elderly females.
  Fact 1.0: In many countries the rate of suicide is highest in the middle-aged or elderly.
  Fact 1.1: The absolute number of suicides is greatest in those between 15 and 29 years old, due to the number of people in this age group.
  Fact 1.2: Worldwide, the average age of suicide is between age 30 and 49 for both men and women.
  Fact 1.3: Half of people who died by suicide were approximately age 40 or younger, and half were older.
  Fact 1.4: In the United States the suicide death rate is greatest in Caucasian men older than 80 years.
  Fact 1.5: In the United States, younger people more frequently attempt suicide than older people, even though the suicide death rate is greatest in men older than 80 years.
  Fact 1.6: Suicide is the second most common cause of death in adolescents.
  Fact 1.7: In young males, suicide is second only to accidental death as a cause of death.
  Fact 1.8: In young males in the developed world, suicide is the cause of nearly 30% of mortality.
  Fact 1.9: In the developing world, suicide rates are similar, but suicide makes up a smaller proportion of overall deaths due to higher rates of death from other types of trauma.
  Fact 1.10: In South-East Asia, in contrast to other areas of the world, deaths from suicide occur at a greater rate in young females than in elderly females.
Sentence 2: According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May 2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church (a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
  Fact 2.0: According to recent estimates, 50% of the population adheres to Christianity.
  Fact 2.1: According to recent estimates, Islam is adhered to by 48% of the population.
  Fact 2.2: According to recent estimates, 2% of the population follows other religions, including traditional African religion and animism.
  Fact 2.3: According to a study made by the Pew Research Center, 63% adhere to Christianity.
  Fact 2.4: According to a study made by the Pew Research Center, 36% adhere to Islam.
  Fact 2.5: Since May 2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church (a Metropolitanate sui juris) and the Evangelical Lutheran church.
  Fact 2.6: All other faiths and denominations in Eritrea are required to undergo a registration process.
  Fact 2.7: Among other things, the Eritrean government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.

Retrieved items:
<item 1>
Suicide
In the Eastern Mediterranean, suicide rates are nearly equivalent between males and females. The highest rate of female suicide is found in South Korea at 22
per 100,000, with high rates in South-East Asia and the Western Pacific generally.A number of reviews have found an increased risk of suicide among transgender,
lesbian, gay, and bisexual people. Among transgender persons rates of attempted suicide are about 40% compared to a general population rate of 5%. This is
believed to in part be due to  social stigmatisation.
</item 1>

<item 2>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 2>

<item 3>
Eswatini
83% of the total population adheres to Christianity, making it the most common religion in Swaziland. Anglican, Protestant and indigenous African churches,
including African Zionist, constitute the majority of the Christians (40%), followed by Roman Catholicism at 20% of the population. On 18 July 2012, Ellinah
Wamukoya, was elected Anglican Bishop of Swaziland, becoming the first woman to be a bishop in Africa. 15% of the population follows traditional religions;
other non-Christian religions practised in the country include Islam (1%), the Bahá'í Faith (0.5%), and Hinduism (0.2%). There are 14 Jewish families.
</item 3>

<item 4>
Suicide
In many countries the rate of suicide is highest in the middle-aged or elderly. The absolute number of suicides however is greatest in those between 15 and 29
years old, due to the number of people in this age group.  Worldwide, the average age of suicide is between age 30 and 49 for both men and women. This means
that half of people who died by suicide were approximately age 40 or younger, and half were older.In the United States the suicide death rate is greatest in
Caucasian men older than 80 years, even though younger people more frequently attempt suicide. It is the second most common cause of death in adolescents and in
young males is second only to accidental death. In young males in the developed world, it is the cause of nearly 30% of mortality. In the developing world rates
are similar, but it makes up a smaller proportion of overall deaths due to higher rates of death from other types of trauma. In South-East Asia, in contrast to
other areas of the world, deaths from suicide occur at a greater rate in young females than elderly females.
</item 4>

<item 5>
Suicide
Globally as of 2012, death by suicide occurs about 1.8 times more often in males than females. In the Western world, males die three to four times more often by
means of suicide than do females. This difference is even more pronounced in those over the age of 65, with tenfold more males than females dying by suicide.
Suicide attempts and self-harm are between two and four times more frequent among females. Researchers have attributed the difference between attempted and
completed suicides among the sexes to males using more lethal means to end their lives. However, separating intentional suicide attempts from non-suicidal
self-harm is not currently done in the United States when gathering statistics at the national level.China has one of the highest female suicide rates in the
world and is the only country where it is higher than that of men (ratio of 0.9). In the Eastern Mediterranean, suicide rates are nearly equivalent between
males and females.
</item 5>

<item 6>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 6>

<item 7>
Africa
Africans profess a wide variety of religious beliefs, and statistics on religious affiliation are difficult to come by since they are often a sensitive topic
for governments with mixed religious populations. According to the World Book Encyclopedia, Islam is the largest religion in Africa, followed by Christianity.
According to Encyclopædia Britannica, 45% of the population are Christians, 40% are Muslims, and 10% follow traditional religions. A small number of Africans
are Hindu, Buddhist, Confucianist, Baha'i, or Jewish. There is also a minority of people in Africa who are irreligious.
</item 7>

<item 8>
Eritrea
In an attempt at reform, Eritrean government officials and NGO representatives have participated in numerous public meetings and dialogues. In these sessions
they have answered questions as fundamental as, "What are human rights?", "Who determines what are human rights?", and "What should take precedence, human or
communal rights?" In 2007, the Eritrean government also banned female genital mutilation. In Regional Assemblies and religious circles, Eritreans themselves
speak out continuously against the use of female circumcision. They cite health concerns and individual freedom as being of primary concern when they say this.
Furthermore, they implore rural peoples to cast away this ancient cultural practice. Additionally, a new movement called Citizens for Democratic Rights in
Eritrea aimed at bringing about dialogue between the government and opposition was formed in early 2009. The group consists of ordinary citizens and some people
close to the government.
</item 8>

<item 9>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 9>

<item 10>
Nigeria
Nigeria is a religiously diverse society, with Islam and Christianity being the most widely professed religions. Nigerians are nearly equally divided into
Christians and Muslims, with a tiny minority of adherents of Animism and other religions. According to one recent estimate, over 40% of Nigeria's population
adheres to Islam (mainly Sunni, other branches are also present). Christianity is practised by 58% of the population (among them 74% are Protestant, 25% Roman
Catholic, 1% other Christian). Adherents of Animism and other religions collectively represent 1.4% of the population.
</item 10>
=== END ITEM id=390b046eceaaa90d ===
