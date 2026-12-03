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

This file has 1 items.

=== ITEM id=ad79b9b8aa379570 ===
Gold sentences and facts:
Sentence 0: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
  Fact 0.0: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh.
  Fact 0.1: The wedding took place on 20 November 1947.
  Fact 0.2: The wedding took place in Westminster Abbey.
  Fact 0.3: Given the rationing of clothing at the time, Princess Elizabeth still had to purchase the material using ration coupons.
  Fact 0.4: The wedding dress was designed by Norman Hartnell.
  Fact 0.5: Hartnell's signature was said to be embroidery.
  Fact 0.6: Hartnell enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks".
  Fact 0.7: The wedding dress was made of soft Damascus Prokar.
  Fact 0.8: The wedding dress had a high neckline, a tailored bodice and a short train.
Sentence 1: Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952. Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas, Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
  Fact 1.0: Elizabeth II (Elizabeth Alexandra Mary) was born 21 April 1926.
  Fact 1.1: Elizabeth II has been Queen of the United Kingdom since 6 February 1952.
  Fact 1.2: Elizabeth II has been Queen of Canada since 6 February 1952.
  Fact 1.3: Elizabeth II has been Queen of Australia since 6 February 1952.
  Fact 1.4: Elizabeth II has been Queen of New Zealand since 6 February 1952.
  Fact 1.5: Elizabeth II is Head of the Commonwealth.
  Fact 1.6: Elizabeth II is Queen of 12 countries that have become independent since her accession.
  Fact 1.7: The 12 countries include Jamaica, Barbados, the Bahamas, Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.

Retrieved items:
<item 1>
Mary of Lancaster
Mary of Lancaster, Baroness Percy (1320 – 1 September 1362), was the youngest surviving child of Henry, 3rd Earl of Lancaster by his wife Maud Chaworth. Through
her father, she was a great-granddaughter of Henry III of England.
</item 1>

<item 2>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 2>

<item 3>
Elizabeth II
Elizabeth's only sibling, Princess Margaret, was born in 1930. The two princesses were educated at home under the supervision of their mother and their
governess, Marion Crawford. Lessons concentrated on history, language, literature and music. Crawford published a biography of Elizabeth and Margaret's
childhood years entitled The Little Princesses in 1950, much to the dismay of the royal family. The book describes Elizabeth's love of horses and dogs, her
orderliness, and her attitude of responsibility. Others echoed such observations: Winston Churchill described Elizabeth when she was two as "a character. She
has an air of authority and reflectiveness astonishing in an infant." Her cousin Margaret Rhodes described her as "a jolly little girl, but fundamentally
sensible and well-behaved".
</item 3>

<item 4>
Westminster Abbey
Since 1066, when Harold Godwinson and William the Conqueror were crowned, the coronations of English and British monarchs have been held there. There have been
at least 16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some
500 years.
</item 4>

<item 5>
Queen Victoria
Through Victoria's reign, the gradual establishment of a modern constitutional monarchy in Britain continued. Reforms of the voting system increased the power
of the House of Commons at the expense of the House of Lords and the monarch. In 1867, Walter Bagehot wrote that the monarch only retained "the right to be
consulted, the right to encourage, and the right to warn". As Victoria's monarchy became more symbolic than political, it placed a strong emphasis on morality
and family values, in contrast to the sexual, financial and personal scandals that had been associated with previous members of the House of Hanover and which
had discredited the monarchy. The concept of the "family monarchy", with which the burgeoning middle classes could identify, was solidified.
</item 5>

<item 6>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 6>

<item 7>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion. Under common law, the Crown
is inherited by a sovereign's children or by a childless sovereign's nearest collateral line. The Bill of Rights 1689 and the Act of Settlement 1701, restrict
succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that are in ``communion with the Church of England ''. Spouses of Roman
Catholics were disqualified from 1689 until the law was amended in 2015. Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 7>

<item 8>
Mercedes of Orléans
Maria de las Mercedes of Orléans (24 June 1860 – 26 June 1878) was Queen of Spain as the first wife of King Alfonso XII. She was born in Madrid, the daughter of
Antoine of Orléans, Duke of Montpensier, and of Infanta Luisa Fernanda of Spain.
</item 8>

<item 9>
Prince Albert Victor, Duke of Clarence and Avondale
Prince Albert Victor, Duke of Clarence and Avondale (Albert Victor Christian Edward; 8 January 1864 – 14 January 1892), was the eldest child of the Prince and
Princess of Wales (later King Edward VII and Queen Alexandra) and grandson of the reigning British monarch, Queen Victoria. From the time of his birth, he was
second in the line of succession to the British throne, but never became king because he died before his father and grandmother.
</item 9>

<item 10>
Consort Yujiulü
Consort Yujiulü (郁久閭椒房, personal name unknown) (died 452), formally Empress Gong (恭皇后, literally "the respectful empress"), was a consort of Tuoba Huang (Crown
Prince Jingmu), a crown prince of the Chinese/Xianbei dynasty Northern Wei. She was the mother of Emperor Wencheng.
</item 10>

<item 11>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 11>

<item 12>
Marie Anne de Bourbon
Marie Anne de Bourbon, "Légitimée de France" (2 October 1666 – 3 May 1739) was the eldest legitimised daughter ("fille légitimée de France") of King Louis XIV
of France and his mistress Louise de La Vallière. At the age of thirteen, she was married to Louis Armand de Bourbon, Prince of Conti and as such was the
Princess of Conti by marriage. Her father's favourite daughter, Marie Anne was widowed in 1685 aged 19. She never married again and had no children. Following
her mother's retirement to a convent, Marie Anne continued to reside at her father's court and was later her mother's heiress. She later became the Duchess of
La Vallière in her own right.
</item 12>

<item 13>
Alice in Wonderland (2010 film)
Helena Bonham Carter as The Red Queen. She is an amalgamation of two Carroll characters: the Red Queen and the Queen of Hearts. Her first name is a play on the
word irascible because she is easily irritated, obstreperous, impatient, and quick to anger. Bonham Carter's head was digitally increased to three times its
original size on screen. The character hates animals, and chooses to use them as servants and furniture. It is implied that the Red Queen beheaded her former
husband, the King. The actress took inspiration from her young daughter Nell, a toddler, stating that, ``The Red Queen is just like a toddler, because she's got
a big head and she's a tyrant. ''
</item 13>

<item 14>
Aircraft carrier
The British Royal Navy is constructing two new larger STOVL aircraft carriers, the Queen Elizabeth class, to replace the three Invincible-class carriers. The
ships will be named HMS Queen Elizabeth and HMS Prince of Wales. They will be able to operate up to 40 aircraft in peace time with a tailored group of up to 50,
and will have a displacement of 70,600 tonnes. The ships are due to become operational from 2020. Their primary aircraft complement will be made up of F-35B
Lightning IIs, and their ship's company will number around 680 with the total complement rising to about 1,600 when the air group is embarked. Defensive weapons
will include the Phalanx Close-In Weapons System for anti-aircraft and anti-missile defence; also 30 mm Automated Small Calibre Guns and miniguns for use
against fast attack craft. The two ships will be the largest warships ever built for the Royal Navy.
</item 14>

<item 15>
Ebba Stenbock
Ebba Stenbock was the daughter of riksråd and Brita Eriksdotter Leijonhufvud, and the sister of Queen Catherine Stenbock. She was the niece of Queen Margareta
Leijonhufvud, and thereby the cousin of the royal children of that marriage, including the future John III of Sweden and Charles IX of Sweden. In 1573, she
married Clas Eriksson Fleming in the house of her sister, the Queen Dowager in Stockholm, and moved with him to Finland. She had three children during her
marriage: the daughters Katarina, Hebla and Margareta, and her son Johan Fleming. In 1594, her spouse was appointed Governor-General of Finland.
</item 15>

<item 16>
George V
George V (George Frederick Ernest Albert; 3 June 1865 -- 20 January 1936) was King of the United Kingdom and the British Dominions, and Emperor of India, from 6
May 1910 until his death in 1936.
</item 16>

<item 17>
Elizabeth II
Elizabeth's many historic visits and meetings include a state visit to the Republic of Ireland and reciprocal visits to and from the Pope. She has seen major
constitutional changes, such as devolution in the United Kingdom, Canadian patriation, and the decolonisation of Africa. She has also reigned through various
wars and conflicts involving many of her realms. She is the world's oldest reigning monarch as well as Britain's longest-lived. In 2015, she surpassed the reign
of her great-great-grandmother, Queen Victoria, to become the longest-reigning British head of state and the longest-reigning queen regnant in world history.
</item 17>

<item 18>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 18>

<item 19>
Edward VIII
Edward was born on 23 June 1894 at White Lodge, Richmond Park, on the outskirts of London during the reign of his great-grandmother Queen Victoria. He was the
eldest son of the Duke and Duchess of York (later King George V and Queen Mary). His father was the son of the Prince and Princess of Wales (later King Edward
VII and Queen Alexandra). His mother was the eldest daughter of the Duke and Duchess of Teck (Francis and Mary Adelaide). At the time of his birth, he was third
in the line of succession to the throne, behind his grandfather and father.
</item 19>

<item 20>
Louise, Princess Royal
Louise, Princess Royal and Duchess of Fife (Louise Victoria Alexandra Dagmar; 20 February 1867 – 4 January 1931) was the third child and the eldest daughter of
the British king Edward VII and Alexandra of Denmark; she was a younger sister of George V. She was the eldest granddaughter of Christian IX of Denmark. In
1905, her father gave her the title of Princess Royal, which is usually bestowed on the eldest daughter of the British monarch if there is no living holder
(e.g. the monarch's sister, designated in the previous reign).
</item 20>

<item 21>
List of monarchs in Britain by length of reign
Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria.
On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
</item 21>

<item 22>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 22>

<item 23>
Queen Victoria
Victoria (Alexandrina Victoria; 24 May 1819 -- 22 January 1901) was Queen of the United Kingdom of Great Britain and Ireland from 20 June 1837 until her death.
On 1 May 1876, she adopted the additional title of Empress of India.
</item 23>

<item 24>
List of British monarchy records
The longest - lived British monarch and ruler is Queen Elizabeth II, the current monarch, who is aged 7004334780000000000 ♠ 91 years, 240 days.
</item 24>

<item 25>
Isabel Stuart
Isabel Stuart (28 August 1676 – 2 March 1681), also called Isabella, was a daughter of the future King James II of England and his second wife, Mary of Modena.
</item 25>

<item 26>
Queen (band)
Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best.
In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together,
including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the
late Mercury.
</item 26>

<item 27>
Princess Louise Margaret of Prussia
Princess Louise Margaret of Prussia (Louise Margaret Alexandra Victoria Agnes; later Duchess of Connaught and Strathearn; 25 July 1860 – 14 March 1917) was a
German princess, and later a member of the British Royal Family, the wife of Prince Arthur, Duke of Connaught and Strathearn. She also served as the Viceregal
Consort of Canada, when her husband served as the Governor General of Canada from 1911 to 1916. King Carl XVI Gustaf of Sweden and Queens Margrethe II of
Denmark and Anne-Marie of Greece are among her great-grandchildren.
</item 27>

<item 28>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 28>

<item 29>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 29>

<item 30>
Mary, Princess Royal and Countess of Harewood
Mary, Princess Royal and Countess of Harewood (Victoria Alexandra Alice Mary; 25 April 1897 – 28 March 1965) was a member of the British royal family. She was
the third child and only daughter of King George V and Queen Mary and was born during the reign of Queen Victoria, her great-grandmother. Mary was the paternal
aunt of the current British monarch, Queen Elizabeth II. Her education started at home. World War I brought Mary out of seclusion as she launched a charity
campaign to support British troops and sailors. She eventually became a nurse. Mary married Viscount Lascelles (later the Earl of Harewood) in 1922. She was an
avid collector of jewellery.
</item 30>

<item 31>
British passport
Safe conduct documents, usually notes signed by the monarch, were issued to foreigners as well as English subjects in medieval times. They were first mentioned
in an Act of Parliament, the Safe Conducts Act in 1414. Between 1540 and 1685, the Privy Council issued passports, although they were still signed by the
monarch until the reign of Charles II when the Secretary of State could sign them instead. The Secretary of State signed all passports in place of the monarch
from 1794 onwards, at which time formal records started to be kept.
</item 31>

<item 32>
Queen Victoria
Her reign of 63 years and seven months was longer than that of any of her predecessors and is known as the Victorian era. It was a period of industrial,
cultural, political, scientific, and military change within the United Kingdom, and was marked by a great expansion of the British Empire. She was the last
British monarch of the House of Hanover. Her son and successor, Edward VII, initiated the House of Saxe-Coburg and Gotha, the line of his father.
</item 32>

<item 33>
Finances of the British royal family
The British royal family is financed mainly by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 33>

<item 34>
Esther
Esther Queen of Persia Queen Esther (1879) by Edwin Long Queen of Persia Reign c. 479 -- c. 465 BC Coronation c. 479 Predecessor Vashti Hadassah c. 492 BC
Achaemenid Empire Burial Hamadan, Iran Spouse King Xerxes I of Persia House Persia Father Abihail (biological), Mordecai (adoptive) Religion Judaism
</item 34>

<item 35>
Ko Yong-hui
Ko Yong-hui (; 26 June 1952 – 13 August 2004), also spelled Ko Young-hee, was the North Korean supreme leader Kim Jong-il's consort and the mother of North
Korea's current leader, Kim Jong-un. Within North Korea she is only referred to by titles, such as "The Respected Mother who is the Most Faithful and Loyal
'Subject' to the Dear Leader Comrade Supreme Commander", "The Mother of Pyongyang", and "The Mother of Great Songun Korea."
</item 35>

<item 36>
Queen Victoria
Victoria's self-imposed isolation from the public diminished the popularity of the monarchy, and encouraged the growth of the republican movement. She did
undertake her official government duties, yet chose to remain secluded in her royal residences—Windsor Castle, Osborne House, and the private estate in Scotland
that she and Albert had acquired in 1847, Balmoral Castle. In March 1864, a protester stuck a notice on the railings of Buckingham Palace that announced "these
commanding premises to be let or sold in consequence of the late occupant's declining business". Her uncle Leopold wrote to her advising her to appear in
public. She agreed to visit the gardens of the Royal Horticultural Society at Kensington and take a drive through London in an open carriage.
</item 36>

<item 37>
Victorian era
Victorian era 1837 -- 1901 Queen Victoria by Bassano (1887) Preceded by Regency era Followed by Edwardian era Monarch Victoria Leader (s) Lord Melbourne Sir
Robert Peel Lord John Russell Lord Derby Lord Aberdeen Lord Palmerston Benjamin Disraeli William Ewart Gladstone Lord Salisbury Lord Rosebery
</item 37>

<item 38>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 38>

<item 39>
Queen Victoria
Victoria married her first cousin, Prince Albert of Saxe-Coburg and Gotha, in 1840. Their nine children married into royal and noble families across the
continent, tying them together and earning her the sobriquet "the grandmother of Europe". After Albert's death in 1861, Victoria plunged into deep mourning and
avoided public appearances. As a result of her seclusion, republicanism temporarily gained strength, but in the latter half of her reign her popularity
recovered. Her Golden and Diamond Jubilees were times of public celebration.
</item 39>

<item 40>
Suthawan Sathirathai
"Than Phu Ying" Suthawan Sathirathai (; ) is the only daughter of Than Phu Ying Busba Kitiyakara (younger sister of Queen Sirikit). She is the wife of Surakiart
Sathirathai, former Deputy Prime Minister in charge of foreign affairs under the government of Thaksin Shinawatra. She was a lecturer in environmental economics
at Chulalongkorn University.
</item 40>

<item 41>
List of British monarchy records
The shortest - reigning monarch was Lady Jane Grey who ruled for 9 days from 6 July until 15 July 1553 (although she was only proclaimed queen by the Lords of
the Council on 10 July). Note: Jane's reign is disputed.
</item 41>

<item 42>
The Faerie Queene
Throughout The Faerie Queene, Spenser creates ``a network of allusions to events, issues, and particular persons in England and Ireland ''including Mary, Queen
of Scots, the Spanish Armada, the English Reformation, and even the Queen herself. It is also known that James VI of Scotland read the poem, and was very
insulted by Duessa -- a very negative depiction of his mother, Mary, Queen of Scots. The Faerie Queene was then banned in Scotland. This led to a significant
decrease in Elizabeth's support for the poem. Within the text, both the Faerie Queene and Belphoebe serve as two of the many personifications of Queen
Elizabeth, some of which are`` far from complimentary''.
</item 42>

<item 43>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 43>

<item 44>
Louise Élisabeth d'Orléans
Louise Élisabeth d'Orléans was one of the seven daughters of Philippe II, Duke of Orléans, and his wife, Françoise Marie de Bourbon. Her mother was a
legitimised daughter of Louis XIV of France and his mistress, Madame de Montespan. She was known as Élisabeth. As a member of the reigning House of Bourbon,
Élisabeth was a "princesse du sang".
</item 44>

<item 45>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 45>

<item 46>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 46>

<item 47>
Westminster Abbey
Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry
III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was
crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The
Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
</item 47>

<item 48>
Buckingham Palace
Buckingham Palace (UK: / ˈbʌkɪŋəm ˈpælɪs /) is the London residence and administrative headquarters of the reigning monarch of the United Kingdom. Located in
the City of Westminster, the palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times
of national rejoicing and mourning.
</item 48>

<item 49>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 49>

<item 50>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 50>

<item 51>
Princess Alexia of the Netherlands
Princess Alexia of the Netherlands, Princess of Orange-Nassau (Alexia Juliana Marcela Laurentien; born 26 June 2005) is the second daughter of King
Willem-Alexander and Queen Máxima. Princess Alexia is a member of the Dutch Royal House and second in the line of succession to the Dutch throne.
</item 51>

<item 52>
Shiranthi Rajapaksa
Shiranthi Wickremesinghe Rajapaksa is the wife of the sixth President of Sri Lanka, Mahinda Rajapaksa and was the First Lady of Sri Lanka from 2005 to 2015. She
is a professional in child psychology and pre-school education.
</item 52>

<item 53>
Queen Victoria
In 1853, Victoria gave birth to her eighth child, Leopold, with the aid of the new anaesthetic, chloroform. Victoria was so impressed by the relief it gave from
the pain of childbirth that she used it again in 1857 at the birth of her ninth and final child, Beatrice, despite opposition from members of the clergy, who
considered it against biblical teaching, and members of the medical profession, who thought it dangerous. Victoria may have suffered from post-natal depression
after many of her pregnancies. Letters from Albert to Victoria intermittently complain of her loss of self-control. For example, about a month after Leopold's
birth Albert complained in a letter to Victoria about her "continuance of hysterics" over a "miserable trifle".
</item 53>

<item 54>
Saint Helena
Executive authority in Saint Helena is vested in Queen Elizabeth II and is exercised on her behalf by the Governor of Saint Helena. The Governor is appointed by
the Queen on the advice of the British government. Defence and Foreign Affairs remain the responsibility of the United Kingdom.
</item 54>

<item 55>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 55>

<item 56>
Bridget of York
Bridget of York (10 November 1480 – 1517) was an English princess, the tenth child and seventh daughter of Edward IV of England and Queen Elizabeth Woodville.
</item 56>

<item 57>
Princess Pei
Princess Pei (裴王后, personal name unknown) (died 354) was the wife of the Chinese state Former Liang's ruler Zhang Chonghua. Very little is known about her,
including when Zhang Chonghua made her his princess. After Zhang Chonghua's death in 353, Zhang Chonghua's brother Zhang Zuo served as regent, and in early 354,
he formally took over the role of ruler, with the approval of the mother of Zhang Chonghua, Princess Dowager Ma (who was said to have had an affair with him).
He then, for reasons unknown, executed Princess Pei.
</item 57>

<item 58>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 58>

<item 59>
Mary II of England
13 February 1689 – 28 December 1694: Her Majesty The QueenThe joint style of William III and Mary II was "William and Mary, by the Grace of God, King and Queen
of England, France and Ireland, Defenders of the Faith, etc." when they ascended the English throne. From 11 April 1689—when the Estates of Scotland recognised
them as sovereigns—the royal couple used the style "William and Mary, by the Grace of God, King and Queen of England, Scotland, France and Ireland, Defenders of
the Faith, etc.".
</item 59>

<item 60>
Queen Dong
Queen Dong (17 October 1623 – 30 July 1681), birth name Dong You, posthumous name Chaowu Wangfei, was the princess consort of Koxinga and mother of Zheng Jing.
</item 60>

<item 61>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 61>

<item 62>
Crown Jewels of the United Kingdom
The Crown Jewels of the United Kingdom, originally the Crown Jewels of England, are 140 royal ceremonial objects kept in the Tower of London, which include the
regalia and vestments worn by British kings and queens at their coronations.
</item 62>

<item 63>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 63>

<item 64>
Finances of the British royal family
The British royal family is financed by the hereditary revenues of the Crown. The British Parliament uses a percentage of the Crown Estate, a part of the
Crown's hereditary revenues belonging to the sovereign that is placed at the disposal of the House of Commons, to meet the costs of the sovereign's official
expenditures. This includes the costs of the upkeep of the various royal residences, staffing, travel and state visits, public engagements, and official
entertainment. Other sources of income include revenues from the Duchies of Lancaster and Cornwall, a parliamentary annuity, and income from private
investments. The Keeper of the Privy Purse is Head of the Privy Purse and Treasurer's Office and has overall responsibility for the management of the
sovereign's financial affairs.
</item 64>

<item 65>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 65>

<item 66>
Westminster Abbey
Westminster Abbey is a collegiate church governed by the Dean and Chapter of Westminster, as established by Royal charter of Queen Elizabeth I in 1560, which
created it as the Collegiate Church of St Peter Westminster and a Royal Peculiar under the personal jurisdiction of the Sovereign. The members of the Chapter
are the Dean and four canons residentiary, assisted by the Receiver General and Chapter Clerk. One of the canons is also Rector of St Margaret's Church,
Westminster, and often holds also the post of Chaplain to the Speaker of the House of Commons.
</item 66>

<item 67>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 67>

<item 68>
Maria Luisa of Savoy
Maria Luisa of Savoy (Maria Luisa Gabriella; 17 September 1688 – 14 February 1714) was a queen consort of Spain by marriage to Philip V of Spain. She acted as
Regent of Spain during the absence of her spouse from 1702 until 1703, and had great influence over him as his adviser, while she was herself in turn influenced
by the Princesse des Ursins.
</item 68>

<item 69>
Lady Arbella Stuart
Lady Arbella Stuart (1575 – 25 September 1615) (or Arabella, or Stewart) was an English noblewoman who was considered a possible successor to Queen Elizabeth I
of England.
</item 69>

<item 70>
Queen (band)
Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie"
Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested
"Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first
charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975
which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music
video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early
1980s, Queen were one of the biggest stadium rock bands in the world.
</item 70>

<item 71>
Westminster Abbey
Since the coronation of William the Conqueror in 1066, all coronations of English and British monarchs have been in Westminster Abbey. There have been at least
16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some 500
years.
</item 71>

<item 72>
Canada
The direct participation of the monarch and the governor general in areas of governance is limited. In practice, their use of the executive powers is directed
by the Cabinet, a committee of ministers of the Crown responsible to the elected House of Commons of Canada and chosen and headed by the prime minister (at
present Justin Trudeau), the head of government. The governor general or monarch may, though, in certain crisis situations exercise their power without
ministerial advice. To ensure the stability of government, the governor general will usually appoint as prime minister the individual who is the current leader
of the political party that can obtain the confidence of a plurality in the House of Commons. The Prime Minister's Office (PMO) is thus one of the most powerful
institutions in government, initiating most legislation for parliamentary approval and selecting for appointment by the Crown, besides the aforementioned, the
governor general, lieutenant governors, senators, federal court judges, and heads of Crown corporations and government agencies. The leader of the party with
the second-most seats usually becomes the leader of Her Majesty's Loyal Opposition and is part of an adversarial parliamentary system intended to keep the
government in check.
</item 72>

<item 73>
Elizabeth Alexeievna (Louise of Baden)
Princess Louise came to Russia in November 1792, when she was chosen by Empress Catherine II of Russia as a bride for her eldest grandson, Grand Duke Alexander
Pavlovich of Russia, the future Tsar Alexander I. Louise converted to the Orthodox Church, took the title of Grand Duchess of Russia and traded the name Louise
Maria for Elizabeth Alexeievna. She married Alexander on 28 September 1793, when he was fifteen and she was fourteen. Initially the marriage was happy.
Elizabeth was beautiful, but shy and withdrawn. She had two daughters, but both died in early childhood. During the reign of her father-in-law, Tsar Paul I,
Elizabeth supported her husband's policies and she was with him on the night of Paul’s assassination.
</item 73>

<item 74>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 74>

<item 75>
Isabella of Valois, Duchess of Bourbon
Isabella of Valois, Duchess of Bourbon or "Isabella of France" (1313 – 26 July 1383), was a Petit Fille of France, and a daughter of Charles of Valois by his
third wife Mahaut of Châtillon. She was the wife of Peter I, Duke of Bourbon.
</item 75>

<item 76>
Cecily of York
Cecily of York, Viscountess Welles (20 March 1469 – 24 August 1507) was an English princess and the third, but eventual second surviving, daughter of Edward IV,
King of England and his queen consort Elizabeth Woodville, daughter of Richard Woodville, 1st Earl Rivers and Jacquetta of Luxembourg. She was First Lady of the
Bedchamber to the queen in 1485–1487.
</item 76>

<item 77>
List of English monarchs
This list of kings and queens of the Kingdom of England begins with Alfred the Great, King of Wessex, one of the petty kingdoms to rule a portion of modern
England. Alfred styled himself King of the Anglo - Saxons and while he was not the first king to lay claim to rule all of the English, his rule represents the
first unbroken line of Kings to rule the whole of England, the House of Wessex. The last monarch of a distinct kingdom of England was Queen Anne, who became
Queen of Great Britain when England merged with Scotland to form a union in 1707. For monarchs after Queen Anne, see List of British monarchs.
</item 77>

<item 78>
Wedding dress of Princess Elizabeth
The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in
Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman
Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain,
lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
</item 78>

<item 79>
Buckingham Palace
Buckingham Palace (UK: ) is the London residence and administrative headquarters of the monarch of the United Kingdom. Located in the City of Westminster, the
palace is often at the centre of state occasions and royal hospitality. It has been a focal point for the British people at times of national rejoicing and
mourning.
</item 79>

<item 80>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 80>

<item 81>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 81>

<item 82>
Jenna Coleman
Jenna - Louise Coleman (born 27 April 1986), professionally known as Jenna Coleman, is an English actress and model. Notable for her work in British television,
she is best known for her roles as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009), Clara Oswald, companion to the Eleventh and Twelfth Doctors in the
science fiction series Doctor Who (2012 -- 2015, 2017) and Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
</item 82>

<item 83>
Queen Victoria
At the start of her reign Victoria was popular, but her reputation suffered in an 1839 court intrigue when one of her mother's ladies-in-waiting, Lady Flora
Hastings, developed an abdominal growth that was widely rumoured to be an out-of-wedlock pregnancy by Sir John Conroy. Victoria believed the rumours. She hated
Conroy, and despised "that odious Lady Flora", because she had conspired with Conroy and the Duchess of Kent in the Kensington System. At first, Lady Flora
refused to submit to a naked medical examination, until in mid-February she eventually agreed, and was found to be a virgin. Conroy, the Hastings family and the
opposition Tories organised a press campaign implicating the Queen in the spreading of false rumours about Lady Flora. When Lady Flora died in July, the
post-mortem revealed a large tumour on her liver that had distended her abdomen. At public appearances, Victoria was hissed and jeered as "Mrs. Melbourne".
</item 83>

<item 84>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 84>

<item 85>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 85>

<item 86>
George Wickham
George Wickham Gender Male Occupation Officer in Colonel Forster's regiment. Income Less than 100 pounds a year. Family Spouse (s) Lydia Bennet Romantic
interest (s) Georgiana Darcy Elizabeth Bennet Mary King
</item 86>

<item 87>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 87>

<item 88>
Queen Victoria
Victoria was pleased when Gladstone resigned in 1885 after his budget was defeated. She thought his government was "the worst I have ever had", and blamed him
for the death of General Gordon at Khartoum. Gladstone was replaced by Lord Salisbury. Salisbury's government only lasted a few months, however, and Victoria
was forced to recall Gladstone, whom she referred to as a "half crazy & really in many ways ridiculous old man". Gladstone attempted to pass a bill granting
Ireland home rule, but to Victoria's glee it was defeated. In the ensuing election, Gladstone's party lost to Salisbury's and the government switched hands
again.
</item 88>

<item 89>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 89>

<item 90>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 90>

<item 91>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 91>

<item 92>
Bank of England £5 note
with Britannia on the front Series C 21 February 1963 1971 31 August 1973 Blue 140 × 85 mm Front: Queen Elizabeth II Back: Seated Britannia First £5 note to
carry portrait of monarch Series D 11 November 1971 29 November 1991 Predominantly blue 145 × 78 mm Front: Queen Elizabeth II Back: Duke of Wellington Series E
7 June 1990 July 2002 21 November 2003 Multicoloured (predominantly turquoise - blue) 135 × 70 mm Front: Queen Elizabeth II Back: George Stephenson Notes issued
from March 1993 featured the denomination symbol ``£5 ''in bolder colours Series E (variant) 21 May 2002 2016 5 May 2017 Multicoloured (predominantly green) 135
× 70 mm Front: Queen Elizabeth II Back: Elizabeth Fry Series G (polymer) 13 September 2016 Multicoloured (greeny - blue) 125 × 65 mm Front: Queen Elizabeth II
Back: Winston Churchill First Bank of England note in polymer
</item 92>

<item 93>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 93>

<item 94>
Mercia
When Æthelflæd died in 918, Ælfwynn, her daughter by Æthelred, succeeded as 'Second Lady of the Mercians', but within six months Edward had deprived her of all
authority in Mercia and taken her into Wessex.
</item 94>

<item 95>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 95>

<item 96>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 96>

<item 97>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 97>

<item 98>
Buckingham Palace
When paying a state visit to Britain, foreign heads of state are usually entertained by the Queen at Buckingham Palace. They are allocated a large suite of
rooms known as the Belgian Suite, situated at the foot of the Minister's Staircase, on the ground floor of the north-facing Garden Wing. The rooms of the suite
are linked by narrow corridors, one of them is given extra height and perspective by saucer domes designed by Nash in the style of Soane. A second corridor in
the suite has Gothic influenced cross over vaulting. The Belgian Rooms themselves were decorated in their present style and named after Prince Albert's uncle
Léopold I, first King of the Belgians. In 1936, the suite briefly became the private apartments of the palace when they were occupied by King Edward VIII.
</item 98>

<item 99>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 99>

<item 100>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 100>
=== END ITEM id=ad79b9b8aa379570 ===
