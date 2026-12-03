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

=== ITEM id=e4c57e20976f0f86 ===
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
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 1>

<item 2>
John Crockett (frontiersman)
John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
</item 2>

<item 3>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 3>

<item 4>
Connie Clausen
Connie Clausen (born Constance Clausen on June 11, 1923, in Menasha, Wisconsin, and died September 7, 1997, in New York City) was an actress, author, and
literary agent.
</item 4>

<item 5>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 5>

<item 6>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 6>

<item 7>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 7>

<item 8>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 8>

<item 9>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 9>

<item 10>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 10>

<item 11>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 11>

<item 12>
Lucilla Andrews
Lucilla Matthew Andrews Crichton (born 20 November 1919 in Suez, Egypt – d. 3 October 2006 in Edinburgh, Scotland) was a British writer of 33 romance novels
from 1954 to 1996, she signed as Lucilla Andrews specialised in hospital romances, and under the pen names Diana Gordon and Joanna Marcus published her first
mystery romances.
</item 12>

<item 13>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 13>

<item 14>
Prince Albert Victor, Duke of Clarence and Avondale
Prince Albert Victor, Duke of Clarence and Avondale (Albert Victor Christian Edward; 8 January 1864 – 14 January 1892), was the eldest child of the Prince and
Princess of Wales (later King Edward VII and Queen Alexandra) and grandson of the reigning British monarch, Queen Victoria. From the time of his birth, he was
second in the line of succession to the British throne, but never became king because he died before his father and grandmother.
</item 14>

<item 15>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 15>

<item 16>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 16>

<item 17>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 17>

<item 18>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 18>

<item 19>
Florimond Claude, Comte de Mercy-Argenteau
He was born in Liège, Belgium, to Antoine, comte de Mercy-Argenteau, and entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz.
He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia, in St. Petersburg at the court of Catherine the Great, and then
Paris at the court of King Louis XV of France in 1766. In Paris, his first work was to strengthen the alliance between France and Austria, which was cemented in
1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria, youngest daughter of Empress Maria Theresa, afterwards
known as Queen Marie Antoinette. When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful
personages at the French court due to his influence over Marie-Antoinette, which made her unpopular with the French nobility and French people.
</item 19>

<item 20>
Claus von Stauffenberg
Stauffenberg's full name was Claus Philipp Maria Justinian, followed by the noble title of "Count of Stauffenberg". He was born in the Stauffenberg castle of
Jettingen between Ulm and Augsburg, in the eastern part of Swabia, at that time in the Kingdom of Bavaria, part of the German Empire. He was the third of four
sons including the twins Berthold and Alexander and his own twin brother Konrad Maria, who died in Jettingen one day after birth on 16 November 1907. His father
was Alfred Klemens Philipp Friedrich Justinian, the last Oberhofmarschall of the Kingdom of Württemberg. His mother was Caroline Schenk Gräfin von Stauffenberg,
née Gräfin von Üxküll-Gyllenband, the daughter of Alfred Richard August Graf von Üxküll-Gyllenband and Valerie Gräfin von Hohenthal.The titles "Graf" and
"Gräfin" mean count and countess, respectively. Schenk (i.e., cupbearer/butler) was an additional hereditary noble title.
</item 20>

<item 21>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 21>

<item 22>
Alice in Wonderland (2010 film)
Helena Bonham Carter as The Red Queen. She is an amalgamation of two Carroll characters: the Red Queen and the Queen of Hearts. Her first name is a play on the
word irascible because she is easily irritated, obstreperous, impatient, and quick to anger. Bonham Carter's head was digitally increased to three times its
original size on screen. The character hates animals, and chooses to use them as servants and furniture. It is implied that the Red Queen beheaded her former
husband, the King. The actress took inspiration from her young daughter Nell, a toddler, stating that, ``The Red Queen is just like a toddler, because she's got
a big head and she's a tyrant. ''
</item 22>

<item 23>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 23>

<item 24>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 24>

<item 25>
Father of Four in the Country
Father of Four in the Country () is a 1955 Danish family film directed by Alice O'Fredericks. It was produced under the ASA Film studio banner.
</item 25>

<item 26>
Clara Edwards
Clara Edwards (originally Bertha Edwards, Bertha Johnson and then Clara Johnson) is a fictional character on the American television sitcom The Andy Griffith
Show (1960 -- 1968). Clara was portrayed by actress Hope Summers.
</item 26>

<item 27>
Alexis Caswell Angell
Angell was the son of James Burrill Angell and Sarah Swope Caswell, and was named for his maternal grandfather, Alexis Caswell, later President of Brown
University. Angell was 14 when his family moved to Ann Arbor, Michigan when his father was appointed President of the University of Michigan. In 1880, he
married Fanny Cary Cooley, daughter of Law Professor Thomas McIntyre Cooley.
</item 27>

<item 28>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 28>

<item 29>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 29>

<item 30>
Diana Bracho
Diana Bracho is the daughter of actor/director Julio Bracho, the niece of actress Andrea Palma and the aunt of actor Julio Bracho (named after his grandfather).
She married Dr. Felipe Bracho, a university professor. They have a daughter, Andrea. She married, secondly, to Rafael Cortes, an artist, designer and painter.
He died in March 2011.
</item 30>

<item 31>
The Color Purple
Celie is a poor, uneducated, 14 - year - old girl living in the American South in the early 1900s. She writes letters to God because her father, Alphonso, beats
her harshly and rapes her continuously. Alphonso has already impregnated Celie once, a pregnancy that resulted in the birth of a boy she called Adam. Alphonso
takes the baby away shortly after his birth. Celie has a second child, a girl she called Olivia whom Alphonso also abducts. Celie's ailing mother dies after
cursing Celie on her deathbed.
</item 31>

<item 32>
Clara Peeters
Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her
career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the
period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but
there is reason to believe she was active in both Flanders and Holland."
</item 32>

<item 33>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 33>

<item 34>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 34>

<item 35>
Paulsdale
Paulsdale, in Mount Laurel Township, New Jersey, was the birthplace and childhood home of Alice Paul, a major leader in the Women's suffrage movement in the
United States. Paulsdale was designated a National Historic Landmark in 1991.
</item 35>

<item 36>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 36>

<item 37>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 37>

<item 38>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 38>

<item 39>
Clara database
The Clara database is a database named after Clara Peeters that is operated by the National Museum of Women in the Arts. It contains biographical information on
18,000 women visual artists of all time periods and nationalities. The information was drawn primarily from materials in NMWA's own archives, but various
portraits used to document the entries were obtained from other libraries in the NMWA's network. The database was updated between 2008 and 2012 and the museum
has plans to incorporate it into their main website.
</item 39>

<item 40>
Father of Four in the Snow
Father of Four in the Snow () is a 1954 Danish family film directed by Alice O'Fredericks and starring Ib Schønberg. It was produced under the ASA Film banner.
</item 40>

<item 41>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 41>

<item 42>
Dolores Claiborne (film)
Dolores Claiborne is a 1995 American psychological thriller drama film directed by Taylor Hackford and starring Kathy Bates, Jennifer Jason Leigh, and David
Strathairn. It is based on the novel of the same name by Stephen King. The plot focuses on the strained relationship between a mother and her daughter, largely
told through flashbacks, after her daughter arrives to her remote hometown on a Maine island where her mother has been accused of murdering the elderly woman
for whom she cared.
</item 42>

<item 43>
Jane Leslie Conly
Jane Leslie Conly (born 1948) is an American author, the daughter of author Robert C. O'Brien. She started her literary work by finishing the manuscript for her
father's "Z for Zachariah" in 1974 after his death.
</item 43>

<item 44>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 44>

<item 45>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 45>

<item 46>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 46>

<item 47>
USS Clara Dolsen (1862)
USS "Clara Dolsen" (1862) was a large steamer captured by the Union Navy during the American Civil War. She served the Union Navy in river operations and as an
"receiving ship" auxiliary.
</item 47>

<item 48>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 48>

<item 49>
Evelyn Einstein
Evelyn Einstein (28 March 1941 – 13 April 2011) was the adopted daughter of Hans Albert Einstein, the son of Albert Einstein.
</item 49>

<item 50>
My Father's Eyes (song)
The song is inspired by the fact that Clapton never met his father, who died in 1985. Describing how Clapton wishes he knew his father, ``My Father's Eyes
''also refers to Clapton's son Conor, who died at age four after falling from an apartment window.`` In it I tried to describe the parallel between looking in
the eyes of my son, and the eyes of the father that I never met, through the chain of our blood'', said Clapton in his autobiography.
</item 50>
=== END ITEM id=e4c57e20976f0f86 ===

=== ITEM id=a77f1b5f88c23bc4 ===
Gold sentences and facts:
Sentence 0: As of April 1, 2010, the date of the 2010 United States Census, the nine most populous U.S. states contain slightly more than half of the total population. The 25 least populous states contain less than one - sixth of the total population. California, the most populous state, contains more people than the 21 least populous states combined.
  Fact 0.0: As of April 1, 2010, the date of the 2010 United States Census, the nine most populous U.S. states contain slightly more than half of the total population
  Fact 0.1: The 25 least populous U.S. states contain less than one-sixth of the total population
  Fact 0.2: California is the most populous U.S. state
  Fact 0.3: California contains more people than the 21 least populous states combined
Sentence 1: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 1.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA
  Fact 1.1: Rio Linda High School has an enrollment of 2,035 students
  Fact 1.2: Rio Linda High School is part of the Twin Rivers Unified School District
  Fact 1.3: Rio Linda High School was formerly part of the Grant Unified School District
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848
  Fact 2.1: Sacramento was founded around an embarcadero
  Fact 2.2: The embarcadero was constructed by John Sutter, Sr. a few years prior
  Fact 2.3: The embarcadero is at the confluence of the American and Sacramento Rivers
Sentence 3: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 3.0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan
  Fact 3.1: Brannan hurriedly set up a store to sell gold prospecting supplies
  Fact 3.2: Brannan walked through the streets of San Francisco holding aloft a vial of gold
  Fact 3.3: Brannan shouted "Gold! Gold! Gold from the American River!"

Retrieved items:
<item 1>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 1>

<item 2>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 2>

<item 3>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 3>

<item 4>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 4>

<item 5>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 5>

<item 6>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 6>

<item 7>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 7>

<item 8>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 8>

<item 9>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 9>

<item 10>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 10>
=== END ITEM id=a77f1b5f88c23bc4 ===

=== ITEM id=914beaf8c853b97c ===
Gold sentences and facts:
Sentence 0: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
  Fact 0.0: Koerner, Ray & Glover was a loose-knit group of three blues musicians.
  Fact 0.1: Koerner, Ray & Glover was from Minneapolis, Minnesota.
  Fact 0.2: John "Spider" Koerner played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 0.3: Dave "Snaker" Ray played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 0.4: Tony "Little Sun" Glover played harmonica in Koerner, Ray & Glover.
  Fact 0.5: Koerner, Ray & Glover were notable figures of the revival of folk music in the 1960s.
  Fact 0.6: Koerner, Ray & Glover were notable figures of the revival of blues in the 1960s.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.6: The Mississippi River's watershed drains all or parts of 31 U.S. states.
  Fact 1.7: The Mississippi River's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.8: The Mississippi River's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.9: The Mississippi River is the fourth-longest river in the world.
  Fact 1.10: The Mississippi River is the fifteenth-largest river in the world by discharge.
  Fact 1.11: The Mississippi River borders or passes through Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis is abundantly rich in water.
  Fact 2.4: Minneapolis has 13 lakes.
  Fact 2.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.6: Many of Minneapolis's lakes and waterways are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.7: Minneapolis was once the world's flour milling capital.
  Fact 2.8: Minneapolis was once a hub for timber.
  Fact 2.9: The city of Minneapolis and its surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.12: Minneapolis is an integral link to the global economy.
  Fact 2.13: Minneapolis is categorized as a global city.
Sentence 3: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
  Fact 3.0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover.
  Fact 3.1: Lots More Blues, Rags and Hollers was released in 1964.

Retrieved items:
<item 1>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 1>

<item 2>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 2>

<item 3>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 3>

<item 4>
More Blues and the Abstract Truth
More Blues and the Abstract Truth is an album by American jazz composer, conductor and arranger Oliver Nelson featuring performances recorded in 1964 for the
Impulse! label.
</item 4>

<item 5>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 5>

<item 6>
Hocking River
The Hocking River (formerly the Hockhocking River) is a right tributary of the Ohio River in southeastern Ohio in the United States.
</item 6>

<item 7>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 7>

<item 8>
Ngaruroro River
The Ngaruroro is one of several rivers that helped form the alluvial Heretaunga Plains at the south end of the coast of Hawke Bay. The course of the Ngaruroro
has changed several times, originally flowing down what is now the Clive River. It changed to much of its present course in 1867 during a major flood. In 1969,
the bottom 4 km of river was diverted more directly to the coast (near Pakowhai Road) in an effort to reduce flooding. The Karamu and Clive remain as rivers,
but drain a smaller catchment.
</item 8>

<item 9>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 9>

<item 10>
Of Rivers and Religion
Of Rivers and Religion is an album by American folk musician John Fahey, released in 1972. It was his first recording on a major label (Reprise Records) and is
credited to John Fahey and His Orchestra. It marked a significant change from Fahey's previous releases, incorporating a backing band and performing songs and
arrangements in a Dixieland jazz style. Although Time picked it as one of the Top Ten albums of 1972, it was also a difficult album to market and had little
enthusiasm at Reprise.
</item 10>

<item 11>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 11>

<item 12>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 12>

<item 13>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 13>

<item 14>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 14>

<item 15>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 15>

<item 16>
Bowling for Soup
Burney and Chandler soon formed the Folkadots, while Wiseman formed Gary & the Wiseman. Burney and Chandler, along with Morrill, also formed the band Slaw.
Around this time, Reddick formed the band Terminal Seasons. Not too long after, Jaret Reddick and Lance Morrill formed coolfork!, which Chris Burney later
joined. The band was in full swing by 1993, playing such venues as the Refuge. A few months later, after forming a band called Rubberneck, the group took the
name Bowling for Soup (inspired by Bowling for Dollars) in 1994, and the band was officially formed in Wichita Falls on June 4, 1994 by Jaret Reddick (lead
vocals, guitar), Chris Burney (guitar, backing vocals), Erik Chandler (bass, backing vocals, acoustic guitar), and Lance Morrill (drums, percussion, backing
vocals). Morrill left the band in 1998 (on good terms) and was replaced by friend Gary Wiseman of Gary and the Wisemen. The band's name was derived from a
comedy act by Steve Martin.
</item 16>

<item 17>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 17>

<item 18>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 18>

<item 19>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 19>

<item 20>
Billy Hill (band)
Billy Hill was an American country music group founded by singer/songwriter/guitarists Dennis Robbins, Bob DiPiero and John Scott Sherrill, along with Reno
Kling (bass guitar) and Martin Parker (drums). Before the group's foundation, Robbins had been a member of The Rockets (later The Detroit Wheels), and Kling
played bass for Steve Earle. Sherrill and Robbins alternated as lead vocalists, but credited the frontman role to a fictional character named Billy Hill and
wrote a biography on the character.
</item 20>
=== END ITEM id=914beaf8c853b97c ===
