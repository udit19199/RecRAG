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

=== ITEM id=6333d49bef817128 ===
Gold sentences and facts:
Sentence 0: Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler, 7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
  Fact 0.0: Alice Clere died in 1538
  Fact 0.1: Alice Clere was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler)
  Fact 0.2: Margaret Ormond was the daughter and co-heiress of Thomas Butler, 7th Earl of Ormond
  Fact 0.3: Alice Clere was the sister of Thomas Boleyn, 1st Earl of Wiltshire
  Fact 0.4: Alice Clere was the aunt of King Henry VIII's second Queen, Anne Boleyn
Sentence 1: Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
  Fact 1.0: Sir William Boleyn lived from 1451 to 10 October 1505
  Fact 1.1: Sir William Boleyn was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London
  Fact 1.2: Sir William Boleyn's wife was Anne Hoo
  Fact 1.3: Sir William Boleyn was the father of Thomas Boleyn, 1st Earl of Wiltshire
  Fact 1.4: Sir William Boleyn was the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn

Retrieved items:
<item 1>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 1>

<item 2>
Anne-Antoinette Diderot
Anne-Antoinette Diderot (born Anne-Antoinette Champion 22 February 1710 – 10 April 1796) was the wife of the pioneer encyclopedist Denis Diderot and the mother
of his only surviving child, Marie-Angélique Diderot (1753–1824).
</item 2>

<item 3>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 3>

<item 4>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 4>

<item 5>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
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
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 7>

<item 8>
Rebecca
Rebecca appears in the Hebrew Bible as the wife of Isaac and the mother of Jacob and Esau. According to biblical tradition, Rebecca was the daughter of Bethuel
the Aramean from Paddan Aram, also called Aram - Naharaim, and sister of Laban the Aramean. She was the grand daughter of Milcah (Sarah's sister according to
Talmudic teachings) and Nahor (brother of Abraham). Rebecca and Isaac were one of the four couples that some believe are buried in the Cave of the Patriarchs,
the other three being Adam and Eve, Abraham and Sarah, and Jacob and Leah.
</item 8>

<item 9>
Jane Leslie Conly
Jane Leslie Conly (born 1948) is an American author, the daughter of author Robert C. O'Brien. She started her literary work by finishing the manuscript for her
father's "Z for Zachariah" in 1974 after his death.
</item 9>

<item 10>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 10>

<item 11>
Claus von Stauffenberg
Stauffenberg's full name was Claus Philipp Maria Justinian, followed by the noble title of "Count of Stauffenberg". He was born in the Stauffenberg castle of
Jettingen between Ulm and Augsburg, in the eastern part of Swabia, at that time in the Kingdom of Bavaria, part of the German Empire. He was the third of four
sons including the twins Berthold and Alexander and his own twin brother Konrad Maria, who died in Jettingen one day after birth on 16 November 1907. His father
was Alfred Klemens Philipp Friedrich Justinian, the last Oberhofmarschall of the Kingdom of Württemberg. His mother was Caroline Schenk Gräfin von Stauffenberg,
née Gräfin von Üxküll-Gyllenband, the daughter of Alfred Richard August Graf von Üxküll-Gyllenband and Valerie Gräfin von Hohenthal.The titles "Graf" and
"Gräfin" mean count and countess, respectively. Schenk (i.e., cupbearer/butler) was an additional hereditary noble title.
</item 11>

<item 12>
Frances E. Allen
Frances Elizabeth "Fran" Allen (born August 4, 1932) is an American computer scientist and pioneer in the field of optimizing compilers. Allen was the first
female IBM Fellow and in 2006 became the first woman to win the Turing Award. Her achievements include seminal work in compilers, program optimization, and
parallelization. Since 2002, she has been a Fellow Emerita from IBM.
</item 12>

<item 13>
Barnabas Collins
Barnabas Collins Jonathan Frid as Barnabas Collins. Dark Shadows character Portrayed by Jonathan Frid (1967 -- 1971, 2010) Ben Cross (1991) Alec Newman (2004)
Johnny Depp (2012) First appearance April 18, 1967 Last appearance May 11, 2012 Profile Species Vampire show Family Parents Naomi Collins (mother) Joshua
Collins (father) Siblings Sarah Collins (sister) Spouse Angelique Bouchard Aunts and uncles Abigail Collins (aunt) Laura Stockbridge Collins (aunt) Jeremiah
Collins (uncle) First cousins Millicent Collins Daniel Collins
</item 13>

<item 14>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 14>

<item 15>
Ebba Stenbock
Ebba Stenbock was the daughter of riksråd and Brita Eriksdotter Leijonhufvud, and the sister of Queen Catherine Stenbock. She was the niece of Queen Margareta
Leijonhufvud, and thereby the cousin of the royal children of that marriage, including the future John III of Sweden and Charles IX of Sweden. In 1573, she
married Clas Eriksson Fleming in the house of her sister, the Queen Dowager in Stockholm, and moved with him to Finland. She had three children during her
marriage: the daughters Katarina, Hebla and Margareta, and her son Johan Fleming. In 1594, her spouse was appointed Governor-General of Finland.
</item 15>

<item 16>
Cecily of York
Cecily of York, Viscountess Welles (20 March 1469 – 24 August 1507) was an English princess and the third, but eventual second surviving, daughter of Edward IV,
King of England and his queen consort Elizabeth Woodville, daughter of Richard Woodville, 1st Earl Rivers and Jacquetta of Luxembourg. She was First Lady of the
Bedchamber to the queen in 1485–1487.
</item 16>

<item 17>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer. He is best known for his work scoring many episodes of "The Simpsons", of
which he had been the sole composer between 1990 and 2017. Clausen has scored or orchestrated music for more than 30 films and television shows, including
"Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off". Clausen received an Honorary Doctorate of Music from the prestigious Berklee College of
Music in 1996.
</item 17>

<item 18>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 18>

<item 19>
Mary of Lancaster
Mary of Lancaster, Baroness Percy (1320 – 1 September 1362), was the youngest surviving child of Henry, 3rd Earl of Lancaster by his wife Maud Chaworth. Through
her father, she was a great-granddaughter of Henry III of England.
</item 19>

<item 20>
Harley Quinn Smith
Smith made her acting debut in her father's film Jay and Silent Bob Strike Back, by portraying the elder Smith's usual character, Silent Bob, as a child. In
2004, she had an uncredited cameo as Tracy Colelli in the drama film Jersey Girl and two years later in the comedy film Clerks II. In 2014, she had a small role
in the thriller film Tusk, a role she reprised in 2016's Yoga Hosers. In January 2016, it was announced that Smith will play her father's character's daughter
in the half - hour comedy Hollyweed.
</item 20>

<item 21>
Nicolaes Pickenoy
He was the son of the Antwerp monumental mason Elias Claeszoon Pickenoy (1565–1640) and Heijltje Laurens s'Jonge (1562–1638), who emigrated to Amsterdam before
Nicolaes Pickenoy was born. In 1621, living near the Oude Kerk, he married Levijntje Bouwens (1599-na 1656), an orphan of 21 years. They had ten children: Sara
and Elias died young.
</item 21>

<item 22>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 22>

<item 23>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 23>

<item 24>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 24>

<item 25>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 25>

<item 26>
A (Pretty Little Liars)
After the revelation of Mona Vanderwaal as the first and original ``A '', she began receiving visits from someone, known as Red Coat, who offered her a
partnership and together they built up the`` A-Team''. The team had many members but disbanded after the season three finale and Big A began working with a
single ally. The identity of the second ``A '', Red Coat, and the leader of the`` A-Team'' was revealed to be CeCe Drake, while her ally that donned the Black
Widow and other Red Coat disguise was revealed to be Sara Harvey. Five years later, a new mysterious entity arises and begins using Emojis to communicate but
later baptizes themselves as ``A.D. '', while the Liars refer to the anonymous figure as Uber A. Then, in the Series Finale,`` A.D.'' reveals themselves to be
Alex Drake, the twin sister of Spencer.
</item 26>

<item 27>
Dolores Claiborne (film)
Dolores Claiborne is a 1995 American psychological thriller drama film directed by Taylor Hackford and starring Kathy Bates, Jennifer Jason Leigh, and David
Strathairn. It is based on the novel of the same name by Stephen King. The plot focuses on the strained relationship between a mother and her daughter, largely
told through flashbacks, after her daughter arrives to her remote hometown on a Maine island where her mother has been accused of murdering the elderly woman
for whom she cared.
</item 27>

<item 28>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 28>

<item 29>
Father of Four in the Snow
Father of Four in the Snow () is a 1954 Danish family film directed by Alice O'Fredericks and starring Ib Schønberg. It was produced under the ASA Film banner.
</item 29>

<item 30>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 30>

<item 31>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 31>

<item 32>
The Color Purple
Celie is a poor, uneducated, 14 - year - old girl living in the American South in the early 1900s. She writes letters to God because her father, Alphonso, beats
her harshly and rapes her continuously. Alphonso has already impregnated Celie once, a pregnancy that resulted in the birth of a boy she called Adam. Alphonso
takes the baby away shortly after his birth. Celie has a second child, a girl she called Olivia whom Alphonso also abducts. Celie's ailing mother dies after
cursing Celie on her deathbed.
</item 32>

<item 33>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 33>

<item 34>
Prince Albert Victor, Duke of Clarence and Avondale
Prince Albert Victor, Duke of Clarence and Avondale (Albert Victor Christian Edward; 8 January 1864 – 14 January 1892), was the eldest child of the Prince and
Princess of Wales (later King Edward VII and Queen Alexandra) and grandson of the reigning British monarch, Queen Victoria. From the time of his birth, he was
second in the line of succession to the British throne, but never became king because he died before his father and grandmother.
</item 34>

<item 35>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 35>

<item 36>
Princess Louise Margaret of Prussia
Princess Louise Margaret of Prussia (Louise Margaret Alexandra Victoria Agnes; later Duchess of Connaught and Strathearn; 25 July 1860 – 14 March 1917) was a
German princess, and later a member of the British Royal Family, the wife of Prince Arthur, Duke of Connaught and Strathearn. She also served as the Viceregal
Consort of Canada, when her husband served as the Governor General of Canada from 1911 to 1916. King Carl XVI Gustaf of Sweden and Queens Margrethe II of
Denmark and Anne-Marie of Greece are among her great-grandchildren.
</item 36>

<item 37>
Father of Four in the Country
Father of Four in the Country () is a 1955 Danish family film directed by Alice O'Fredericks. It was produced under the ASA Film studio banner.
</item 37>

<item 38>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 38>

<item 39>
Alexis Caswell Angell
Angell was the son of James Burrill Angell and Sarah Swope Caswell, and was named for his maternal grandfather, Alexis Caswell, later President of Brown
University. Angell was 14 when his family moved to Ann Arbor, Michigan when his father was appointed President of the University of Michigan. In 1880, he
married Fanny Cary Cooley, daughter of Law Professor Thomas McIntyre Cooley.
</item 39>

<item 40>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 40>

<item 41>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 41>

<item 42>
USS Clara Dolsen (1862)
USS "Clara Dolsen" (1862) was a large steamer captured by the Union Navy during the American Civil War. She served the Union Navy in river operations and as an
"receiving ship" auxiliary.
</item 42>

<item 43>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 43>

<item 44>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 44>

<item 45>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 45>

<item 46>
Lady Arbella Stuart
Lady Arbella Stuart (1575 – 25 September 1615) (or Arabella, or Stewart) was an English noblewoman who was considered a possible successor to Queen Elizabeth I
of England.
</item 46>

<item 47>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 47>

<item 48>
Mary, Princess Royal and Countess of Harewood
Mary, Princess Royal and Countess of Harewood (Victoria Alexandra Alice Mary; 25 April 1897 – 28 March 1965) was a member of the British royal family. She was
the third child and only daughter of King George V and Queen Mary and was born during the reign of Queen Victoria, her great-grandmother. Mary was the paternal
aunt of the current British monarch, Queen Elizabeth II. Her education started at home. World War I brought Mary out of seclusion as she launched a charity
campaign to support British troops and sailors. She eventually became a nurse. Mary married Viscount Lascelles (later the Earl of Harewood) in 1922. She was an
avid collector of jewellery.
</item 48>

<item 49>
Peregrine White
Peregrine White (c. November 20, 1620 -- July 20, 1704) was the first baby boy born on the Mayflower in the harbor of Massachusetts, the second baby born on the
Mayflower's historic voyage, and the first known English child born to the Pilgrims in America. His parents, William White and his pregnant wife Susanna, with
their son Resolved White and two servants, came on the Pilgrim ship Mayflower in 1620. Peregrine White was born while the Mayflower lay at anchor in the harbor
at Cape Cod. In later life he became a person of note in Plymouth Colony, active in both military and government affairs.
</item 49>

<item 50>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 50>

<item 51>
Clara database
The Clara database is a database named after Clara Peeters that is operated by the National Museum of Women in the Arts. It contains biographical information on
18,000 women visual artists of all time periods and nationalities. The information was drawn primarily from materials in NMWA's own archives, but various
portraits used to document the entries were obtained from other libraries in the NMWA's network. The database was updated between 2008 and 2012 and the museum
has plans to incorporate it into their main website.
</item 51>

<item 52>
Isabella of Valois, Duchess of Bourbon
Isabella of Valois, Duchess of Bourbon or "Isabella of France" (1313 – 26 July 1383), was a Petit Fille of France, and a daughter of Charles of Valois by his
third wife Mahaut of Châtillon. She was the wife of Peter I, Duke of Bourbon.
</item 52>

<item 53>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 53>

<item 54>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 54>

<item 55>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 55>

<item 56>
Big Little Lies (TV series)
Reese Witherspoon as Madeline Martha Mackenzie Nicole Kidman as Celeste Wright Shailene Woodley as Jane Chapman Alexander Skarsgård as Perry Wright, Celeste's
husband Adam Scott as Ed Mackenzie, Madeline's husband Zoë Kravitz as Bonnie Carlson, Nathan's second wife James Tupper as Nathan Carlson, Madeline's ex-husband
Jeffrey Nordling as Gordon Klein, Renata's husband Laura Dern as Renata Klein Kathryn Newton as Abigail Carlson (season 2, recurring season 1), Madeline's elder
daughter Sarah Sokolovic as Tori Bachman (season 2, recurring season 1) Meryl Streep as Mary Louise Wright (season 2), Perry's mother Crystal Fox as Elizabeth
Howard (season 2)
</item 56>

<item 57>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 57>

<item 58>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 58>

<item 59>
Virginia Dare
Virginia Dare (born August 18, 1587, date of death unknown) was the first English child born in a New World English overseas possession, and was named after the
territory of Virginia, her birthplace. Her parents were Ananias Dare and Eleanor White (also spelled Ellinor or Elyonor).
</item 59>

<item 60>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 60>

<item 61>
Diana Bracho
Diana Bracho is the daughter of actor/director Julio Bracho, the niece of actress Andrea Palma and the aunt of actor Julio Bracho (named after his grandfather).
She married Dr. Felipe Bracho, a university professor. They have a daughter, Andrea. She married, secondly, to Rafael Cortes, an artist, designer and painter.
He died in March 2011.
</item 61>

<item 62>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 62>

<item 63>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 63>

<item 64>
Larry Alcala
He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón
Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university
from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
</item 64>

<item 65>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 65>

<item 66>
Constance of Burgundy
Constance of Burgundy (8 May 1046 – 1093) was the daughter of Duke Robert I of Burgundy and Helie de Semur-en-Brionnais. She was Queen consort of Castile and
León by her marriage to Alfonso VI of León and Castile. She was the granddaughter of King Robert II of France, the second monarch of the French Capetian
dynasty. She was the mother of Urraca of León, who succeeded her father in both Castile and León.
</item 66>

<item 67>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 67>

<item 68>
Hans Albert Einstein
Hans Albert Einstein ( ; May 14, 1904 – July 26, 1973) was a Swiss-American engineer and educator, the second child and first son of Albert Einstein and Mileva
Marić. Hans A. Einstein was a long-time professor of Hydraulic Engineering at the University of California, Berkeley.
</item 68>

<item 69>
Through the Looking-Glass
Chapter Twelve -- Which dreamed it?: The story ends with Alice recalling the speculation of the Tweedle brothers, that everything may have, in fact, been a
dream of the Red King, and that Alice might herself be no more than a figment of his imagination. One final poem is inserted by the author as a sort of epilogue
which suggests that life itself is but a dream.
</item 69>

<item 70>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 70>

<item 71>
My Father's Eyes (song)
The song is inspired by the fact that Clapton never met his father, who died in 1985. Describing how Clapton wishes he knew his father, ``My Father's Eyes
''also refers to Clapton's son Conor, who died at age four after falling from an apartment window.`` In it I tried to describe the parallel between looking in
the eyes of my son, and the eyes of the father that I never met, through the chain of our blood'', said Clapton in his autobiography.
</item 71>

<item 72>
List of Chicago Med characters
Cornelius Rhodes (D.W. Moffett) is the father of Dr. Connor Rhodes. He runs the family business Dolen Rhodes, a high - end department store started by his
father. His wife Elizabeth died at some point before the pilot. As the only son and heir to the family fortune, Connor was expected to follow his father into
the family business but eschews it for medicine. Elizabeth's death and Connor's choice to go into medicine lead to a bitter estrangement between father and son.
</item 72>

<item 73>
Clara Peeters
Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her
career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the
period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but
there is reason to believe she was active in both Flanders and Holland."
</item 73>

<item 74>
Marie Anne de Bourbon
Marie Anne de Bourbon, "Légitimée de France" (2 October 1666 – 3 May 1739) was the eldest legitimised daughter ("fille légitimée de France") of King Louis XIV
of France and his mistress Louise de La Vallière. At the age of thirteen, she was married to Louis Armand de Bourbon, Prince of Conti and as such was the
Princess of Conti by marriage. Her father's favourite daughter, Marie Anne was widowed in 1685 aged 19. She never married again and had no children. Following
her mother's retirement to a convent, Marie Anne continued to reside at her father's court and was later her mother's heiress. She later became the Duchess of
La Vallière in her own right.
</item 74>

<item 75>
Clive Hale
Clive Hale (1937 – 5 June 2005) was an Australian television news and current affairs presenter on the Australian Broadcasting Corporation (ABC) for 38 years.
</item 75>

<item 76>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 76>

<item 77>
Isabel Stuart
Isabel Stuart (28 August 1676 – 2 March 1681), also called Isabella, was a daughter of the future King James II of England and his second wife, Mary of Modena.
</item 77>

<item 78>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 78>

<item 79>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 79>

<item 80>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 80>

<item 81>
Paulsdale
Paulsdale, in Mount Laurel Township, New Jersey, was the birthplace and childhood home of Alice Paul, a major leader in the Women's suffrage movement in the
United States. Paulsdale was designated a National Historic Landmark in 1991.
</item 81>

<item 82>
John Crockett (frontiersman)
John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
</item 82>

<item 83>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 83>

<item 84>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 84>

<item 85>
Lucilla Andrews
Lucilla Matthew Andrews Crichton (born 20 November 1919 in Suez, Egypt – d. 3 October 2006 in Edinburgh, Scotland) was a British writer of 33 romance novels
from 1954 to 1996, she signed as Lucilla Andrews specialised in hospital romances, and under the pen names Diana Gordon and Joanna Marcus published her first
mystery romances.
</item 85>

<item 86>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 86>

<item 87>
Florimond Claude, Comte de Mercy-Argenteau
He was born in Liège, Belgium, to Antoine, comte de Mercy-Argenteau, and entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz.
He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia, in St. Petersburg at the court of Catherine the Great, and then
Paris at the court of King Louis XV of France in 1766. In Paris, his first work was to strengthen the alliance between France and Austria, which was cemented in
1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria, youngest daughter of Empress Maria Theresa, afterwards
known as Queen Marie Antoinette. When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful
personages at the French court due to his influence over Marie-Antoinette, which made her unpopular with the French nobility and French people.
</item 87>

<item 88>
Frédéric Chopin
In 1836, at a party hosted by Marie d'Agoult, Chopin met the French author George Sand (born [Amantine] Aurore [Lucile] Dupin). Short (under five feet, or 152
cm), dark, big-eyed and a cigar smoker, she initially repelled Chopin, who remarked, "What an unattractive person la Sand is. Is she really a woman?" However,
by early 1837 Maria Wodzińska's mother had made it clear to Chopin in correspondence that a marriage with her daughter was unlikely to proceed. It is thought
that she was influenced by his poor health and possibly also by rumours about his associations with women such as d'Agoult and Sand. Chopin finally placed the
letters from Maria and her mother in a package on which he wrote, in Polish, "My tragedy".
</item 88>

<item 89>
Evelyn Einstein
Evelyn Einstein (28 March 1941 – 13 April 2011) was the adopted daughter of Hans Albert Einstein, the son of Albert Einstein.
</item 89>

<item 90>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 90>

<item 91>
Elizabeth Alexeievna (Louise of Baden)
Princess Louise came to Russia in November 1792, when she was chosen by Empress Catherine II of Russia as a bride for her eldest grandson, Grand Duke Alexander
Pavlovich of Russia, the future Tsar Alexander I. Louise converted to the Orthodox Church, took the title of Grand Duchess of Russia and traded the name Louise
Maria for Elizabeth Alexeievna. She married Alexander on 28 September 1793, when he was fifteen and she was fourteen. Initially the marriage was happy.
Elizabeth was beautiful, but shy and withdrawn. She had two daughters, but both died in early childhood. During the reign of her father-in-law, Tsar Paul I,
Elizabeth supported her husband's policies and she was with him on the night of Paul’s assassination.
</item 91>

<item 92>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 92>

<item 93>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 93>

<item 94>
Clara Edwards
Clara Edwards (originally Bertha Edwards, Bertha Johnson and then Clara Johnson) is a fictional character on the American television sitcom The Andy Griffith
Show (1960 -- 1968). Clara was portrayed by actress Hope Summers.
</item 94>

<item 95>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 95>

<item 96>
Fleur Adcock
Fleur Adcock; the oldest of two sisters; was born in Papakura by Cyril John Adcock and Irene Robinson Adcock. She spent eight (8) years in England. Marilyn
Duckworth; her sibling is the novelist. Fleur Adcock studied Classics at Victoria University of Wellington, graduating with an MA. She worked as an assistant
lecturer and later an assistant librarian at the University of Otago in Dunedin until 1962. She was married to two famous New Zealand literary personalities. In
August 1952, she married Alistair Campbell (divorced 1958). Then in February 1962 she married Barry Crump, divorcing in 1963.
</item 96>

<item 97>
Grace Fernald
Grace Maxwell Fernald (November 29, 1879 – January 16, 1950) was an educational psychologist and influential figure in early twentieth century literacy
education. Fernald established "the first clinic for remedial instruction in 1921 at the University of California, Los Angeles". Tracing tactile learning
tendencies back to Quintilian, Séguin, and Montessori, Fernald's kinesthetic spelling and reading method prompted struggling students to trace words. Years of
research culminated in 1943 with her classic work, "Remedial Techniques in Basic School Subjects". The popular kinesthetic method anchors modern instruction in
the areas of special education and remedial reading. Kinesthetic learning is also included as one of Howard Gardner's multiple intelligences. Fernald's notion
of incorporating the physical with the auditory, verbal, and visual elements of reading instruction, now known as "VAKT", multimodal learning, or multisensory
imagery, continues to guide educators today.
</item 97>

<item 98>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 98>

<item 99>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 99>

<item 100>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 100>
=== END ITEM id=6333d49bef817128 ===

=== ITEM id=a7cd115a41953595 ===
Gold sentences and facts:
Sentence 0: Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
  Fact 0.0: A Valley girl is a socio-economic stereotype depicting a class of women.
  Fact 0.1: The Valley girl stereotype is characterized by the colloquial California English dialect Valleyspeak.
  Fact 0.2: The Valley girl stereotype is characterized by materialism.
Sentence 1: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 1.0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 1.1: Samuel Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.2: Samuel Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 1.3: Samuel Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: The founding of Sacramento was around an embarcadero.
  Fact 2.2: John Sutter, Sr., the father of John Augustus Sutter, Jr., constructed the embarcadero a few years prior.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 1>

<item 2>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 2>

<item 3>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 3>

<item 4>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 4>

<item 5>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 5>

<item 6>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 6>

<item 7>
Valley girl
Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
</item 7>

<item 8>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 8>

<item 9>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 9>

<item 10>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 10>
=== END ITEM id=a7cd115a41953595 ===
