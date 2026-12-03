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

=== ITEM id=390594b3eb0a7667 ===
Gold sentences and facts:
Sentence 0: Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
  Fact 0.0: Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser.
  Fact 0.1: Buckpasser was sired by Tom Fool.
  Fact 0.2: Tom Fool was the 1953 United States Horse of the Year.
  Fact 0.3: Buckpasser was out of the Hill Prince mare Bayou.
  Fact 0.4: Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur.
  Fact 0.5: Batteur won the Santa Monica Handicap, Santa Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap.
  Fact 0.6: Batteur won the New York Handicap.
Sentence 1: Immaculately bred, Tompion was the son of the Hall of Fame horse Tom Fool. His damsire was Count Fleet, the 1943 U.S. Triple Crown champion. During his racing career he was owned by Cornelius Vanderbilt Whitney and trained by Robert L. Wheeler.
  Fact 1.0: Tompion was immaculately bred.
  Fact 1.1: Tompion was the son of the Hall of Fame horse Tom Fool.
  Fact 1.2: Tompion's damsire was Count Fleet.
  Fact 1.3: Count Fleet was the 1943 U.S. Triple Crown champion.
  Fact 1.4: During his racing career, Tompion was owned by Cornelius Vanderbilt Whitney.
  Fact 1.5: During his racing career, Tompion was trained by Robert L. Wheeler.

Retrieved items:
<item 1>
Polemon II of Pontus
Polemon II's father died in 8 BC. His mother then married King Archelaus of Cappadocia, and the family had moved to Cappadocia, where Polemon II was raised,
along with his siblings, at the court of his stepfather. Archelaus died in 17, whereupon Polemon II and his mother moved back to Pontus. From 17 until 38,
Polemon II lived as a private citizen in Pontus and assisted his mother in the administration of their realm. When his mother died in 38, Polemon II succeeded
his mother as the sole ruler of Pontus, Colchis and Cilicia.
</item 1>

<item 2>
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 2>

<item 3>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 3>

<item 4>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 4>

<item 5>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 5>

<item 6>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 6>

<item 7>
Tompion
Immaculately bred, Tompion was the son of the Hall of Fame horse Tom Fool. His damsire was Count Fleet, the 1943 U.S. Triple Crown champion. During his racing
career he was owned by Cornelius Vanderbilt Whitney and trained by Robert L. Wheeler.
</item 7>

<item 8>
Ebenezer Child
Child was an American composer and compiler of sacred music in the early nineteenth century. He was also a farmer and town official in Vermont.
</item 8>

<item 9>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 9>

<item 10>
Christopher Robin Milne
Christopher Robin Milne (21 August 1920 – 20 April 1996) was an English bookseller and the only son of author A. A. Milne. As a child, he was the basis of the
character Christopher Robin in his father's Winnie-the-Pooh stories and in two books of poems.
</item 10>

<item 11>
Antoine Jacob
Antoine Jacob was the son of Zacharie Jacob, who was the first to adopt Montfleury as a stage name and had achieved great fame as an actor and playwright
himself. Both were associated with the Hôtel de Bourgogne theatre troupe, an institution supported by King Louis XIV, and Antoine was to marry Marie-Marguerite
de Soulas, daughter of the comedian Floridor in same troupe in 1665.
</item 11>

<item 12>
Thoma Çami
Thoma Çami was a Cham Albanian leader and one of the main contributors to the revival of Albanian culture during the National Renaissance of Albania. He was a
founder and the first chairman of the organization "Bashkimi", the best-known cultural club of the Albanian National Awakening. He also wrote the first
scholarly history book for Albanian schools, but died before the Albanian declaration of independence.
</item 12>

<item 13>
Donkey
A male donkey or ass is called a jack, a female a jenny or jennet; a young donkey is a foal. Jack donkeys are often used to mate with female horses to produce
mules; the biological ``reciprocal ''of a mule, from a stallion and jenny as its parents instead, is called a hinny.
</item 13>

<item 14>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 14>

<item 15>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 15>

<item 16>
The Punishment of Tythus
The Punishment of Tythus is a mythological painting by Titian dating to 1549 and now in the Museo del Prado. It shows the punishment of the giant Tityos from
Greek mythology.
</item 16>

<item 17>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 17>

<item 18>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 18>

<item 19>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 19>

<item 20>
The Prince and the Pauper
The Prince and the Pauper is a novel by American author Mark Twain. It was first published in 1881 in Canada, before its 1882 publication in the United States.
The novel represents Twain's first attempt at historical fiction. Set in 1547, it tells the story of two young boys who are identical in appearance: Tom Canty,
a pauper who lives with his abusive father in Offal Court off Pudding Lane in London, and Prince Edward, son of King Henry VIII.
</item 20>

<item 21>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 21>

<item 22>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 22>

<item 23>
William Stephen Raikes Hodson
William Stephen Raikes Hodson (19 March 1821 – 11 March 1858) was a British leader of irregular light cavalry during the Indian Rebellion of 1857, commonly
referred to as the Indian Mutiny or the Sepoy Mutiny. He was known as "Hodson of Hodson's Horse".
</item 23>

<item 24>
Alluvial (horse)
Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill
Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa
Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
</item 24>

<item 25>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 25>

<item 26>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 26>

<item 27>
Nick Bottom
Nick Bottom is a character in Shakespeare's "A Midsummer Night's Dream" who provides comic relief throughout the play. A weaver by trade, he is famously known
for getting his head transformed into that of a donkey by the elusive Puck. Bottom and Puck are the only two characters who converse with and progress the three
central stories in the whole play. Puck is first introduced in the fairies' story and creates the drama of the lovers' story by messing up who loves whom, and
places the donkey head on Bottom's in his story. Similarly, Bottom is performing in a play in his story intending it to be presented in the lovers' story, as
well as interacting with Titania in the fairies' story.
</item 27>

<item 28>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 28>

<item 29>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 29>

<item 30>
Marius Pontmercy
Marius Pontmercy () is a fictional character, one of the protagonists of Victor Hugo’s 1862 novel "Les Misérables". He is a young student, and the suitor of
Cosette. Believing Cosette lost to him, and determined to die, he joins the revolutionary association Friends of the ABC, which he associates with, but is not a
part of, as they take part in the 1832 June Rebellion. Facing death in the fight, his life is saved by Jean Valjean, and he subsequently weds Cosette, a young
woman whom Valjean had raised as his own.
</item 30>

<item 31>
Thomas Prichard Rossiter
Thomas Prichard Rossiter (1818 – 1871) was a 19th-century American artist known for his portraits and paintings of historical scenes.
</item 31>

<item 32>
Henri-Nompar de Caumont, duc de La Force
Henri-Nompar de Caumont, duc de La Force (1582 – January 1678) was Duc de La Force and peer of France. He was the son of Marshal of France, Jacques-Nompar de
Caumont, duc de La Force and Charlotte de Gontaut, daughter of Marshal Armand de Gontaut, baron de Biron. First marquis de Castelnau, later Duc de La Force
after the death of his brother, he served King Louis XIII on many occasions in the army, under his father, as Maréchal-de-camp.
</item 32>

<item 33>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 33>

<item 34>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 34>

<item 35>
John Paxton
John Paxton (May 21, 1911, Kansas City, Missouri - January 5, 1985, Santa Monica, California) was an American screenwriter. He was married to Sarah Jane, who
worked in public relations for 20th Century Fox.
</item 35>

<item 36>
Vincent Voiture
Vincent Voiture (24 February 1597 – 26 May 1648), French poet and writer of prose, was the son of a rich wine merchant of Amiens. He was introduced by a
schoolfellow, the count Claude d'Avaux, to Gaston, Duke of Orléans, and accompanied him to Brussels and Lorraine on diplomatic missions.
</item 36>

<item 37>
Distorted Humor
Distorted Humor's sire is Forty Niner, 1987's Eclipse Award winning Outstanding Two-Year-Old Male Horse by the champion sire, Mr. Prospector. Distorted Humor's
dam was Danzig's Beauty by Danzig. Distorted Humor was her second foal. (Danzig's Beauty died June 17, 2006, at the age of 19 due to colic. She'd given birth in
April 2006, to her last foal, a filly by Empire Maker. Of her eight starters, six were winners.)
</item 37>

<item 38>
Francis I of France
He was a recurring character in the Showtime series The Tudors, opposite Jonathan Rhys Meyers as Henry VIII and Natalie Dormer as Anne Boleyn. Francis is played
by French actor, Emmanuel Leconte.
</item 38>

<item 39>
Nicolaes Pickenoy
He was the son of the Antwerp monumental mason Elias Claeszoon Pickenoy (1565–1640) and Heijltje Laurens s'Jonge (1562–1638), who emigrated to Amsterdam before
Nicolaes Pickenoy was born. In 1621, living near the Oude Kerk, he married Levijntje Bouwens (1599-na 1656), an orphan of 21 years. They had ten children: Sara
and Elias died young.
</item 39>

<item 40>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 40>

<item 41>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 41>

<item 42>
Isabella of Valois, Duchess of Bourbon
Isabella of Valois, Duchess of Bourbon or "Isabella of France" (1313 – 26 July 1383), was a Petit Fille of France, and a daughter of Charles of Valois by his
third wife Mahaut of Châtillon. She was the wife of Peter I, Duke of Bourbon.
</item 42>

<item 43>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 43>

<item 44>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 44>

<item 45>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 45>

<item 46>
Pierre-Charles Bridan
Pierre-Charles Bridan was a pupil of his father, the sculptor Charles-Antoine Bridan. He attended the Académie royale de peinture et de sculpture where he won
the Prix de Rome in 1791. Around 1812, he participated in the project to design of the Elephant of the Bastille. Bridan completed the plaster full-scale model
of the elephant in 1814.
</item 46>

<item 47>
Pension Mimosas
1924. Louise Noblet keeps a small hotel, the Pension Mimosas, on the Côte d'Azur in the south of France, with her husband Gaston who is also a supervisor in
local casino. Many of their clientele are luckless gamblers hoping for success in the local casino. Childless themselves, Louise and Gaston have been bringing
up the young Pierre while his father serves a prison sentence, but they are dismayed when the father is released early and comes to take back his son.
</item 47>

<item 48>
Theo Carver
The character was created by then head writer Dena Higley and introduced as the newborn son of Salem's mayor Abe Carver and his doctor wife, Lexie Carver. Child
actors, Chase and Tyler Johnson appeared in the role from 2003 to 2004, Kavi Faquir from 2006 to 2007, and Amyrh Harris in 2007. In 2008, child actor Terrell
Ransom, Jr. stepped into the role as the character was diagnosed with autism. Theo's autism diagnosis proved to be the character's most significant storyline as
well as his close friendship with Ciara Brady. Ransom was beloved by fans and critics and also earned two Young Artist Award nominations for his portrayal of
Theo.
</item 48>

<item 49>
Teri Byrne
Byrne grew up in Atlanta and spent a lot of time in the stables in which her father raised Arabian horses. She devoted much of her time to speaking out against
cruelty to animals and the inhumane treatment of greyhounds and saddlebred horses. Byrne later graduated from Arizona State University with Honors in
Communication.
</item 49>

<item 50>
Tahmasp I
Tahmasp I (; , ) (22 February 1514 – 14 May 1576) was an influential Shah of Iran, who enjoyed the longest reign of any member of the Safavid dynasty. He was
the son and successor of Ismail I.
</item 50>

<item 51>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 51>

<item 52>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 52>

<item 53>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 53>

<item 54>
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 54>

<item 55>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 55>

<item 56>
Miracle of the White Stallions
Miracle of the White Stallions is a 1963 film released by Walt Disney starring Robert Taylor (playing Alois Podhajsky), Lilli Palmer, and Eddie Albert. It is
the story of the evacuation of the Lipizzaner horses from the Spanish Riding School in Vienna during World War II.
</item 56>

<item 57>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 57>

<item 58>
Tom Postilio
Tom Postilio is an American luxury real estate broker, television personality, and former professional singer. He is a broker at Douglas Elliman, the largest
real estate brokerage in the New York Metropolitan area and the fourth largest real estate company in the United States. He is known for brokering high-end
luxury real estate to a celebrity clientele and is a star of the HGTV reality television show "Selling New York".
</item 58>

<item 59>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 59>

<item 60>
Gomer
Gomer (גֹּמֶר, Standard Hebrew "Gómer", Tiberian Hebrew "Gōmer", ; ) was the eldest son of Japheth (and of the Japhetic line), and father of Ashkenaz, Riphath,
and Togarmah, according to the "Table of Nations" in the Hebrew Bible (Genesis 10).
</item 60>

<item 61>
Philippe I, Duke of Orléans
Philippe, Duke of Orléans (21 September 1640 – 9 June 1701) was the younger son of Louis XIII of France and his wife, Anne of Austria. His older brother was the
famous "Sun King", Louis XIV. Styled Duke of Anjou from birth, Philippe became Duke of Orléans upon the death of his uncle Gaston in 1660. In 1661, Philippe
also received the dukedoms of Valois and Chartres. Following Philippe's victory in battle in 1671, Louis XIV added the dukedom of Nemours, the marquisates of
Coucy and Folembray, and the countships of Dourdan and Romorantin. During the reign of his brother he was known simply as "Monsieur", the traditional style at
the court of France for the younger brother of the king.
</item 61>

<item 62>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 62>

<item 63>
John Crockett (frontiersman)
John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
</item 63>

<item 64>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 64>

<item 65>
Alfred, Lord Tennyson
The Right Honourable The Lord Tennyson FRS Alfred Tennyson, 1st Baron Tennyson, by George Frederic Watts (1817 - 1904) 6 August 1809 Somersby, Lincolnshire,
England 6 October 1892 (1892 - 10 - 06) (aged 83) Lurgashall, Sussex, England Resting place Westminster Abbey Occupation Poet Laureate (1850 - 1892) Alma mater
Trinity College, Cambridge (no degree) Literary movement Victorian Spouse Emily Sellwood (m. 1850) Children Hallam Tennyson, 2nd Baron Tennyson Hon. Lionel
Tennyson
</item 65>

<item 66>
Mill Tract Farm
Mill Tract Farm, also known as the George Boone Homestead, is a historic house and farm complex located in Exeter Township, Berks County, Pennsylvania. The
original section of the house was built about 1750, with a western addition built about 1790 and rear additions completed between 1790 and 1820. It is a
two-story, five-bay, L-shaped fieldstone dwelling in the Georgian style. Also on the property are a -story, stone grist mill (c. 1728); early-19th-century,
-story, fieldstone tenant house; large, late-18th-century stone-and-frame barn; stone pig pen; and two-story, stone horse barn. The grist mill was purportedly
built by George Boone, III, grandfather of frontiersman Daniel Boone, who received the original land grant.
</item 66>

<item 67>
Mount Tomah, New South Wales
Mount Tomah is a locality and a mountain that is located in the Blue Mountains region of the state of New South Wales, Australia. The locality is known for the
Blue Mountains Botanic Garden on the Bells Line of Road.
</item 67>

<item 68>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 68>

<item 69>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 69>

<item 70>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 70>

<item 71>
Pōmare V
Pōmare V (3 November 1839 – 12 June 1891) was the last monarch of Tahiti, reigning from 1877 until his forced abdication in 1880. He was the son of Queen Pōmare
IV.
</item 71>

<item 72>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 72>

<item 73>
List of How I Met Your Mother characters
James reveals that Gary Blauman was one of the guys that he cheated on Tom with in`` Gary Blauman''. Future Ted explains to his children that James and Tom did
eventually get back together, and raised Eli and Sadie as a happy family.
</item 73>

<item 74>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 74>

<item 75>
Luke Duke
Lucas K. ``Luke ''Duke was born on November 6, 1951, Luke is a fictional character in the American television series The Dukes of Hazzard which ran from 1979 to
1985. Luke was played by Tom Wopat.
</item 75>

<item 76>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 76>

<item 77>
Peregrine White
Peregrine White (c. November 20, 1620 -- July 20, 1704) was the first baby boy born on the Mayflower in the harbor of Massachusetts, the second baby born on the
Mayflower's historic voyage, and the first known English child born to the Pilgrims in America. His parents, William White and his pregnant wife Susanna, with
their son Resolved White and two servants, came on the Pilgrim ship Mayflower in 1620. Peregrine White was born while the Mayflower lay at anchor in the harbor
at Cape Cod. In later life he became a person of note in Plymouth Colony, active in both military and government affairs.
</item 77>

<item 78>
Vito Corleone
Vito Andolini Corleone is a fictional character in Mario Puzo's novel "The Godfather" and in the first two of Francis Ford Coppola's film trilogy. He is
portrayed by Marlon Brando in "The Godfather" and then, as a young man, by Robert De Niro in "The Godfather Part II". He is an orphaned Sicilian immigrant who
builds a Mafia empire. Upon his death, Michael, his youngest son, succeeds him as the don of the Corleone crime family.
</item 78>

<item 79>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 79>

<item 80>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 80>

<item 81>
Thomas S. Hinde
Thomas Spottswood Hinde (April 19, 1785 – February 9, 1846) was an American newspaper editor, opponent of slavery, author, historian, real estate investor,
Methodist minister and a founder of the city of Mount Carmel, Illinois. Members of the Hinde family were prominent in Virginia, Kentucky, Ohio, and Illinois.
His sons Charles T. Hinde became a shipping magnate and Edmund C. Hinde an adventurer. He was the father-in-law of judge Charles H. Constable.
</item 81>

<item 82>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 82>

<item 83>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 83>

<item 84>
Vipsania Marcella
Vipsania Marcella Agrippina or Marcellina or Vipsania Tertia (born 27 BC or later) was perhaps the only daughter of Roman statesman Marcus Vipsanius Agrippa by
his second wife Claudia Marcella Major. If so, she was the first grandchild to Octavia Minor and first great-niece to Roman Emperor Augustus. If she truly had
the name Marcella, there is no way that she was a daughter of Agrippa's first wife, Caecilia Attica. She and her elder sister Vipsania Agrippina were married
off to Quintus Haterius (cos. 5 BC), Publius Quinctilius Varus (cos. 13 BC) and Tiberius (also cos. 13 BC) respectively. Cornelius Nepos "Att". 19 records the
birth of Tiberius's future wife before the death of Atticus. She and Haterius had a son, Q. Haterius Agrippa, who was consul in AD 22 at a youthful age
(probably the legal minimum of age 33 with a ten-year dispensation as a grandson of Agrippa).
</item 84>

<item 85>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 85>

<item 86>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 86>

<item 87>
The Horse That Bud Bought
The Horse That Bud Bought is the fourth studio album from heavy metal band Galactic Cowboys. The album title comes from the lyrics to the song "Oregon". The
song is derived from real life events where bassist Monty Colvin and his family (mother and father) sold all of their worldly goods and joined a cult that lived
in a commune up in the mountains of Oregon. The cult leader was upset that Monty's father had bought him a horse and told him he had to give it to the whole
"family".
</item 87>

<item 88>
Blue Horses
Blue Horses or Die grossen blauen Pferde ("The Large Blue Horses") is a 1911 painting by German painter and printmaker Franz Marc (1880–1916).
</item 88>

<item 89>
Antonio Tosti
Antonio Tosti (4 October 1776 – 20 March 1866) was Catholic Cardinal-Priest of San Pietro in Montorio in Rome and later Camerlengo of the Sacred College of
Cardinals and Librarian of the Vatican Library.
</item 89>

<item 90>
The Adventures of Milo and Otis
The film opens in 1986 on Nippon Farm with a mother cat named Moth Ari who has given birth to kittens. One of the kittens is named Milo (``Chatran ''(チャトラン,
Chatoran) in the Japanese version), and has a habit of being too curious and getting himself into trouble. He finds a pug - nosed pug puppy named Otis (``
Poosky'' (プー助, Pūsuke) in the Japanese version), and they soon become friends. When Milo is playing inside a box floating in the river, he accidentally drifts
downstream. Otis runs after Milo. Milo goes on many adventures, escaping one incident after another.
</item 90>

<item 91>
John I, Count of Foix
John I, Count of Foix also known as "Jean de Foix-Grailly" (1382 – 4 May 1436) was Count of Foix from 1428 until his death in 1436. He succeeded his mother
Isabella, Countess of Foix. His father was Archambaud de Grailly.
</item 91>

<item 92>
Gallant Fox
Gallant Fox, a bay horse with a white blaze, was foaled at Claiborne Farm in Paris, Kentucky, and was one of many leading American racehorses sired by the
French-bred stallion Sir Gallahad III. His dam was the mare Marguerite, who also produced Gallant Fox's full brother Fighting Fox, whose wins included the Grand
Union Hotel Stakes, the Wood Memorial Stakes, and the Carter Handicap. Owned by the Belair Stud of Collington, Maryland, Gallant Fox was trained by "Sunny Jim"
Fitzsimmons and ridden in his major victories by Earl Sande.
</item 92>

<item 93>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 93>

<item 94>
Indotyphlops braminus
This species is parthenogenetic and all specimens collected so far have been female. They lay eggs or may bear live young. Up to eight offspring are produced -
all female and all genetically identical.
</item 94>

<item 95>
Portrait of a Young Englishman
Portrait of a Young Englishman ("Portrait of a Young Man with Grey Eyes") is a 1540–45 portrait by Titian, now held in the Palazzo Pitti. Its subject is
unidentified, but may be Henry Howard, Ottavio Farnese or Ippolito Rominaldi.
</item 95>

<item 96>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 96>

<item 97>
Jay Silverheels
Jay Silverheels achieved his greatest fame as Tonto on The Lone Ranger. The fictional story line maintains that a small group of Texas Rangers were massacred,
with only a ``lone ''survivor. The Lone Ranger and Tonto then ride throughout the West to assist those challenged by the lawless element. Their expenses and
bullets are provided through a silver mine owned by The Lone Ranger, who also names his horse`` Silver''. Being irreplaceable in his role, Silverheels appeared
in the film sequels: The Lone Ranger (1956) and The Lone Ranger and the Lost City of Gold (1958).
</item 97>

<item 98>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 98>

<item 99>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 99>

<item 100>
Louis, Duke of Burgundy
Louis, Duke of Burgundy and later Dauphin of France (16 August 1682 – 18 February 1712) was the eldest son of Louis, Grand Dauphin, and father of Louis XV, and
briefly heir-apparent to the throne from his father's death in April 1711 to his own death 10 months later. Until he became the official Dauphin of France upon
his father's death in 1711, he was known as Le Petit Dauphin to distinguish him from his father, who was known as "le Grand Dauphin". His legitimate male
progeny died out in 1883.
</item 100>
=== END ITEM id=390594b3eb0a7667 ===

=== ITEM id=4f4360f865a44045 ===
Gold sentences and facts:
Sentence 0: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 0.0: Aaron Spelling was born on April 22, 1923.
  Fact 0.1: Aaron Spelling died on June 23, 2006.
  Fact 0.2: Aaron Spelling was an American film and television producer.
  Fact 0.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 0.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 0.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 0.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 0.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 0.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 0.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 0.10: Aaron Spelling also served as producer of Mod Squad (1968-1973).
  Fact 0.11: Aaron Spelling also served as producer of The Rookies (1972-1976).
  Fact 0.12: Aaron Spelling also served as producer of Sunset Beach (1997-1999).
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch stars Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel.
  Fact 1.3: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.4: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.5: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Growing Up American: How Vietnamese Children Adapt to Life in the United States, by Min Zhou and Carl L. Bankston III is one of the most influential books on the Vietnamese American experience. Published in 1998 by the Russell Sage Foundation, it is widely used in college classes on international migration, contemporary American history, and Asian Studies. The book emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American young people.
  Fact 2.0: Growing Up American: How Vietnamese Children Adapt to Life in the United States is a book by Min Zhou and Carl L. Bankston III.
  Fact 2.1: Growing Up American is one of the most influential books on the Vietnamese American experience.
  Fact 2.2: Growing Up American was published in 1998 by the Russell Sage Foundation.
  Fact 2.3: Growing Up American is widely used in college classes on international migration.
  Fact 2.4: Growing Up American is widely used in college classes on contemporary American history.
  Fact 2.5: Growing Up American is widely used in college classes on Asian Studies.
  Fact 2.6: Growing Up American emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American young people.

Retrieved items:
<item 1>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 1>

<item 2>
Growing Up American
Growing Up American: How Vietnamese Children Adapt to Life in the United States, by Min Zhou and Carl L. Bankston III is one of the most influential books on
the Vietnamese American experience. Published in 1998 by the Russell Sage Foundation, it is widely used in college classes on international migration,
contemporary American history, and Asian Studies. The book emphasizes the role of Vietnamese communities in promoting the adaptation of Vietnamese American
young people.
</item 2>

<item 3>
Diary of a Wimpy Kid
Diary of a Wimpy Kid Cover of the first edition of the book Author Jeff Kinney Illustrator Jeff Kinney Cover artist Jeff Kinney Chad W. Beckerman Country United
States Language English Series Diary of a Wimpy Kid Genre Comedy, Young adult fiction Publisher Amulet Books Publication date April 1, 2007 Media type Print
(paperback, hardcover) Pages 221 ISBN 978 - 0 - 14 - 330383 - 1 Followed by Diary of a Wimpy Kid: Rodrick Rules
</item 3>

<item 4>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 4>

<item 5>
Flashbacks (book)
Flashbacks: A Personal and Cultural History of an Era is Timothy Leary's autobiography, published in 1983. It was reprinted in 1990 and 1997. The new edition
has a foreword by William S. Burroughs, and a new afterword by Leary.
</item 5>

<item 6>
Home: A Memoir of My Early Years
Home: A Memoir of My Early Years is a best-selling memoir written by Julie Andrews. It was published on April 1, 2008, by Hyperion.
</item 6>

<item 7>
The Diary of a Young Girl
The Diary of a Young Girl, also known as The Diary of Anne Frank, is a book of the writings from the Dutch language diary kept by Anne Frank while she was in
hiding for two years with her family during the Nazi occupation of the Netherlands. The family was apprehended in 1944, and Anne Frank died of typhus in the
Bergen - Belsen concentration camp in 1945. The diary was retrieved by Miep Gies, who gave it to Anne's father, Otto Frank, the family's only known survivor,
just after the war was over. The diary has since been published in more than 60 languages.
</item 7>

<item 8>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 8>

<item 9>
Dreams from My Father
Dreams from My Father: A Story of Race and Inheritance (1995) is a memoir by Barack Obama, who was elected as U.S. President in 2008. It explores events of his
early years, up until his entry into law school in 1988. Obama published the memoir in July 1995, when he was starting his political campaign for Illinois
Senate. He had been elected as the first African - American president of the Harvard Law Review in 1990. According to The New York Times, Obama modeled Dreams
from My Father on Ralph Ellison's novel Invisible Man.
</item 9>

<item 10>
Seventeen (Tarkington novel)
Seventeen: A Tale of Youth and Summer Time and the Baxter Family Especially William is a humorous novel by Booth Tarkington that gently satirizes first love, in
the person of a callow 17-year-old, William Sylvanus Baxter. "Seventeen" takes place in a small city in the Midwestern United States shortly before World War I.
It was published as sketches in the "Metropolitan Magazine" in 1914, and collected in a single volume in 1916, when it was the bestselling novel in the United
States.
</item 10>
=== END ITEM id=4f4360f865a44045 ===
