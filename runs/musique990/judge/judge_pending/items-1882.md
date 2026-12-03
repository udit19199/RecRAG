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

=== ITEM id=15496d342b3deff6 ===
Gold sentences and facts:
Sentence 0: Xiao Liwu is the sixth cub born to his mother Bai Yun, and the fifth for his father Gao Gao. He has one half-sister, Hua Mei, through Bai Yun. He also has two full brothers, Mei Sheng and Yun Zi, and two full sisters, Su Lin and Zhen Zhen. Like his full siblings, he was conceived via natural mating.
  Fact 0.0: Xiao Liwu is the sixth cub born to his mother Bai Yun.
  Fact 0.1: Xiao Liwu is the fifth cub for his father Gao Gao.
  Fact 0.2: Xiao Liwu has one half-sister, Hua Mei, through Bai Yun.
  Fact 0.3: Xiao Liwu has two full brothers, Mei Sheng and Yun Zi.
  Fact 0.4: Xiao Liwu has two full sisters, Su Lin and Zhen Zhen.
  Fact 0.5: Xiao Liwu was conceived via natural mating, like his full siblings.
Sentence 1: Bai Yun (; born September 7, 1991) is a female giant panda sheltered at the San Diego Zoo. Bai Yun was the first successful birth of a giant panda at the Wolong Giant Panda Research Center in China. She has been at the San Diego Zoo since September 10, 1996. Bai Yun gave birth to her sixth cub in 2012 since arriving at the San Diego Zoo, considered the most surviving pandas born at a breeding facility outside of native China. Bai Yun returned to China with her sixth cub in May, 2019, as the 23-year conservation loan of the pandas came to an end between China and San Diego Zoo Global.
  Fact 1.0: Bai Yun was born on September 7, 1991.
  Fact 1.1: Bai Yun is a female giant panda sheltered at the San Diego Zoo.
  Fact 1.2: Bai Yun was the first successful birth of a giant panda at the Wolong Giant Panda Research Center in China.
  Fact 1.3: Bai Yun has been at the San Diego Zoo since September 10, 1996.
  Fact 1.4: Bai Yun gave birth to her sixth cub in 2012 since arriving at the San Diego Zoo.
  Fact 1.5: Bai Yun's sixth cub is considered one of the most surviving pandas born at a breeding facility outside of native China.
  Fact 1.6: Bai Yun returned to China with her sixth cub in May 2019.
  Fact 1.7: Bai Yun's return to China in May 2019 came as the 23-year conservation loan of the pandas came to an end between China and San Diego Zoo Global.

Retrieved items:
<item 1>
Princess Pei
Princess Pei (裴王后, personal name unknown) (died 354) was the wife of the Chinese state Former Liang's ruler Zhang Chonghua. Very little is known about her,
including when Zhang Chonghua made her his princess. After Zhang Chonghua's death in 353, Zhang Chonghua's brother Zhang Zuo served as regent, and in early 354,
he formally took over the role of ruler, with the approval of the mother of Zhang Chonghua, Princess Dowager Ma (who was said to have had an affair with him).
He then, for reasons unknown, executed Princess Pei.
</item 1>

<item 2>
Old Mother Riley's Circus
Old Mother Riley's Circus is a 1941 British comedy film directed by Thomas Bentley and starring Arthur Lucan, Kitty McShane and John Longden. Old Mother Riley
takes over a struggling circus and makes a huge success of it. The trade ad poster proclaims, "A LAUGH - A YELL - A ROAR - A LUCANQUAKE!" The film was made at
the Rock Studios in Elstree by British National Films. It was the final film by Bentley, who had been a leading British director during the silent era and early
sound era.
</item 2>

<item 3>
Xiao Shuxian
Xiao Shuxian (Simplified Chinese: 萧淑娴; Traditional Chinese: 蕭淑嫻; Pinyin: Xiāo Shúxián; sometimes spelled Hsiao Shu-sien) (4 April 1905 in Tianjin – 26 November
1991 in Beijing) was a Chinese composer and music educator.
</item 3>

<item 4>
Li Kening
It is not known where or when Li Kening was born, but it is known that he was Li Keyong's youngest brother and therefore would have been born after 856, when Li
Keyong was born. Their father was the ethnic Shatuo general Li Guochang, whose name was originally Zhuye Chixin but was later bestowed the Tang Dynasty imperial
clan name of Li and a new name of Guochang, but because Li Kening's birth year is unknown, it is not known whether he would have been born with the name of Li
or Zhuye. He was said to be kind and filially pious, and (despite his eventual fate) described to be the most virtuous among Li Keyong's brothers and cousins.
</item 4>

<item 5>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 5>

<item 6>
Louise Sophie of Hanau-Lichtenberg
Countess Louise Sophie of Hanau-Lichtenberg (11 April 1662 in Bischofsheim am Hohen Steg – 9 April 1751 in Ottweiler) was a daughter of Johann Reinhard II,
Count of Hanau-Lichtenberg (1628-1666) and Countess Palatine Anna Magdalena of Birkenfeld-Bischweiler (1640-1693).
</item 6>

<item 7>
Yuan Can
Yuan Can (420–477), originally named Yuan Minsun, courtesy name Jingqian, was a high-level official of the Liu Song dynasty who, near the end of the dynasty,
made a futile attempt to prevent the general Xiao Daocheng from gaining sufficient power to take the throne.
</item 7>

<item 8>
Alice in Wonderland (2010 film)
Helena Bonham Carter as The Red Queen. She is an amalgamation of two Carroll characters: the Red Queen and the Queen of Hearts. Her first name is a play on the
word irascible because she is easily irritated, obstreperous, impatient, and quick to anger. Bonham Carter's head was digitally increased to three times its
original size on screen. The character hates animals, and chooses to use them as servants and furniture. It is implied that the Red Queen beheaded her former
husband, the King. The actress took inspiration from her young daughter Nell, a toddler, stating that, ``The Red Queen is just like a toddler, because she's got
a big head and she's a tyrant. ''
</item 8>

<item 9>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 9>

<item 10>
Winnie-the-Pooh
On 19 February 2007 Disney lost a court case in Los Angeles which ruled their ``misguided claims ''to dispute the licensing agreements with Slesinger, Inc. were
unjustified, but a federal ruling of 28 September 2009, again from Judge Florence - Marie Cooper, determined that the Slesinger family had granted all trademark
and copyright rights to Disney, although Disney must pay royalties for all future use of the characters. Both parties have expressed satisfaction with the
outcome.
</item 10>

<item 11>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 11>

<item 12>
Zhen Zhen
Zhen Zhen () is a female giant panda born on August 3, 2007 to Bai Yun and Gao Gao at the San Diego Zoo. Her name means "Precious". She is Bai Yun's fourth cub,
and Gao Gao's third. Zhen Zhen has one half sibling, Hua Mei, and four full siblings, Mei Sheng, Su Lin, Yun Zi, and Xiao Liwu. Like her full siblings, Zhen
Zhen was conceived via natural mating.
</item 12>

<item 13>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 13>

<item 14>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada
</item 14>

<item 15>
Lin Chih-chieh
Lin Chih-chieh (; born 11 June 1982 in Hualien County, Taiwan) is a Taiwanese professional basketball player of Amis descent. During his career with the Taiwan
Beer club of the Super Basketball League (SBL), Lin has won one Regular Season most valuable player (MVP) award, two back-to-back Championship Series MVP
awards, and two scoring champion titles. Dubbed "The Beast" (野獸) by local media, Lin is renowned for his ability to boost his team's morale by making
sensational plays and is among the most beloved basketball players in Taiwan.
</item 15>

<item 16>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 16>

<item 17>
Xiao Zixian
Xiao Zixian (, 489–537), courtesy name Jingyang (景陽), formally Viscount Jiao of Ningdu (寧都驕子), was a historian and author, best known for producing the "Book of
Qi".
</item 17>

<item 18>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 18>

<item 19>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 19>

<item 20>
The Black Tavern
The Black Tavern is a 1972 Hong Kong "wuxia" film directed by Teddy Yip and produced by the Shaw Brothers Studio, starring Shih Szu.
</item 20>

<item 21>
Loup Garou (album)
Loup Garou (French for "werewolf") is an album released in 1995 by Willy DeVille. First released in Europe in 1995 on the EastWest label, it was released the
following year in the United States on the Discovery label. It was recorded in Los Angeles and produced by John Philip Shenale, who also produced DeVille’s
"Backstreets of Desire" album.
</item 21>

<item 22>
Dumbo
BULLET::::- Verna Felton as Elephant Matriarch, the well-meaning but pompous leader of the elephants who is initially cold toward Dumbo. Felton also voices Mrs.
Jumbo, Dumbo's mother, who speaks only once in the film to give Dumbo's name.
</item 22>

<item 23>
Nightcrawler (comics)
After hinting for many years that Mystique was indeed Nightcrawler's biological mother, it was confirmed by writer Scott Lobdell in X-Men Unlimited # 4. In
2003, it was revealed that although Mystique was married to a wealthy German, Herr Wagner, Nightcrawler's father was Azazel, a member of a race of demonic -
looking mutants known as the Neyaphem which date back to Biblical times that were banished to another dimension by a race of angelic mutants. The storyline was
furthered by the revelation that fellow X-Man Archangel's healing blood did not heal Nightcrawler, and in fact caused him great pain.
</item 23>

<item 24>
You Wenhui
You Wenhui (; born October 20, 1979 in Shanghai) is a female Chinese beach volleyball player who competed in the 2004 Summer Olympics.
</item 24>

<item 25>
California mule deer
Rutting season occurs in autumn when the does come into estrus for a period lasting only several days. Males exhibit aggressive behavior in competing for mates.
Does begin estrus again if they do not become pregnant. The gestation period is about 200 days, with fawns arriving in the spring; the young remain with mothers
throughout the summer and are weaned in the autumn. The buck's antlers fall off in the winter, and commence growing once more in spring in anticipation of next
autumn's rut.
</item 25>

<item 26>
Lion
The lion dance is a traditional dance in Chinese culture in which performers in lion costumes mimic a lion's movements, often with musical accompaniment from
cymbals, drums and gongs. They are performed at Chinese New Year, the August Moon Festival and other celebratory occasions for good luck.
</item 26>

<item 27>
Anhua Gao
Anhua Gao was born in 1949 in Nanjing, Jiangsu Province, China. Gao's parents were both veteran Communists, and People's Liberation Army (PLA) high officials.
Both parents died when Gao was a small child, of a combination of the effects of malnutrition and very poor medical care. After their deaths, they were hailed
as revolutionary martyrs by the Maoist government, a title which protected Gao and her siblings from the worst excesses of the Cultural Revolution but did not
spare Gao extreme hardship, persecution and even torture.
</item 27>

<item 28>
Lion
Singapore derives its name from the Malay words singa (lion) and pora (city/fortress), which in turn is from the Tamil-Sanskrit சிங்க singa सिंह siṃha and पुर
புர pura, which is cognate to the Greek πόλις, pólis. According to the Malay Annals, this name was given by a fourteenth-century Sumatran Malay prince Sang Nila
Utama, who, on alighting the island after a thunderstorm, spotted an auspicious beast that appeared to be a lion on the shore.The lion is a common motif in
Chinese art; it was first used in art during the late Spring and Autumn period (fifth or sixth century BC) and became more popular during the Han Dynasty (206
BC – AD 220) when imperial guardian lions started to be placed in front of imperial palaces for protection. Because lions have never been native to China, early
depictions were somewhat unrealistic; after the introduction of Buddhist art to China in the Tang Dynasty after the sixth century AD, lions were usually
depicted wingless with shorter, thicker bodies and curly manes.
</item 28>

<item 29>
Zhu Yunlai
Zhu Yunlai (; born 1957; in Changsha, Hunan), also known as Levin Zhu, is a Chinese businessman. He is the eldest son of Zhu Rongji, a former Premier of the
People's Republic of China. In 1994, he graduated from the University of Wisconsin, studying atmospheric science.
</item 29>

<item 30>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 30>

<item 31>
Bai Yun
Bai Yun (; born September 7, 1991) is a female giant panda sheltered at the San Diego Zoo. Bai Yun was the first successful birth of a giant panda at the Wolong
Giant Panda Research Center in China. She has been at the San Diego Zoo since September 10, 1996. Bai Yun gave birth to her sixth cub in 2012 since arriving at
the San Diego Zoo, considered the most surviving pandas born at a breeding facility outside of native China. Bai Yun returned to China with her sixth cub in
May, 2019, as the 23-year conservation loan of the pandas came to an end between China and San Diego Zoo Global.
</item 31>

<item 32>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 32>

<item 33>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 33>

<item 34>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 34>

<item 35>
Xiao Shan Going Home
Xiao Shan Going Home () is a Chinese featurette directed by Jia Zhangke. The film, running around one hour in length, was made by Jia while he was attending the
Beijing Film Academy and stars his friend, classmate, and now frequent collaborator, Wang Hongwei in the titular role.
</item 35>

<item 36>
Xiao Liwu
Xiao Liwu is the sixth cub born to his mother Bai Yun, and the fifth for his father Gao Gao. He has one half-sister, Hua Mei, through Bai Yun. He also has two
full brothers, Mei Sheng and Yun Zi, and two full sisters, Su Lin and Zhen Zhen. Like his full siblings, he was conceived via natural mating.
</item 36>

<item 37>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 37>

<item 38>
Yu Lihua
Yu Lihua was born in Shanghai and went to university in Taiwan, taking history at National Taiwan University. Then she went to the United States to do a
graduate degree in journalism at UCLA and then to teach Chinese literature in the Department of Comparative University at the State University of New York.
</item 38>

<item 39>
The Wolverine (film)
Meanwhile, Yukio arrives and kills Dr. Green. As Logan fights the Silver Samurai. The Silver Samurai severs Logan's adamantium claws and begins to extract
Logan's healing abilities through his bone marrow, revealing himself to be Ichirō, who had faked his death. Ichirō regains his youth, but Mariko intervenes and
stabs Ichirō with Logan's severed claws. Logan regenerates his bone claws and kills Ichirō. Logan collapses and has one final hallucination of Jean, in which he
decides to finally let her go. Mariko becomes CEO of Yashida Industries and bids farewell to Logan as he prepares to leave Japan. Yukio vows to stay by Logan's
side as his bodyguard, and they depart to places unknown.
</item 39>

<item 40>
Queen Dong
Queen Dong (17 October 1623 – 30 July 1681), birth name Dong You, posthumous name Chaowu Wangfei, was the princess consort of Koxinga and mother of Zheng Jing.
</item 40>

<item 41>
Angwantibo
The males mate with all available females whose territory overlaps with theirs. Copulation takes place hanging onto a branch. Gestation lasts 130 days and
births are of a single offspring. The juvenile clasps itself first to the belly of the mother and later she may park her offspring on a branch while she goes
searching for food. Within three to four months the young are weaned, at about six months it leaves its mother, and at an age of eight to ten months it becomes
fully mature. The life expectancy of angwantibos is at most 13 years.
</item 41>

<item 42>
Consort Dowager Zhao
Very little is known about the future Consort Dowager Zhao's background. It is known that she was considered very beautiful and was favored by Liu Yan. In 920,
she gave birth to his third son Liu Hongdu — who would effectively become his oldest son since Liu Hongdu's older brothers Liu Yaoshu (劉耀樞) and Liu Guitu (劉龜圖)
would both die early. During Liu Yan's "Dayou" era (928-942), she would receive the imperial consort title "Zhaoyi" (昭儀).
</item 42>

<item 43>
Gao Wei
In 565, with astrological signs indicating that the imperial position should be changed, Emperor Wucheng's favored officials He Shikai and Zu Ting, wanting to
ingratiate themselves with Empress Hu and Gao Wei as well, suggested that Emperor Wucheng avoid the ill fortune by passing the throne to Gao Wei. Emperor
Wucheng agreed, and Gao Wei, at age eight, became emperor, although Emperor Wucheng, carrying the title of "Taishang Huang" (retired emperor), retained the
actual powers. Emperor Wucheng created Gao Wei's wife Crown Princess Hulü empress.
</item 43>

<item 44>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 44>

<item 45>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 45>

<item 46>
Consort Chen Farong
Emperor Ming died in 472, and was succeeded by his son Liu Yu (Emperor Houfei). Because Liu Zhun, as the emperor's brother, carried the title of Prince of
Ancheng, Consort Chen was honored as the Princess Dowager of Ancheng. After the impulsive and violent Emperor Houfei was assassinated in 477, the general Xiao
Daocheng effectively took over the government and made Liu Zhun a puppet emperor. Consort Chen, as the emperor's mother, was honored as "Consort Dowager" (皇太妃)
but not as empress dowager—that title belonged to Emperor Ming's wife Empress Wang. Xiao forced Emperor Shun to yield the throne to him in 479, ending Liu Song
and starting Southern Qi, and Emperor Shun was created the Prince of Ruyin. Accordingly, Consort Chen became known as the Princess Dowager of Ruyin. Later that
year, the former Emperor Shun was killed by soldiers who were supposed to protect him, and Xiao then ordered a general killing of the Liu clan. It appeared
unlikely that Consort Chen would have been killed in the slaughter, although it is not known when she died.
</item 46>

<item 47>
Yao Defen
Yao Defen was born to poor farmers in the town of Liuan in the Anhui province of Shucheng County. At birth she weighed . When she was eleven years old she was
about 188 centimetres (6 ft 2 in) tall. She was 210 centimetres (6 ft 9 in) tall by the age of fifteen years.
</item 47>

<item 48>
The Rippling Blossom
The Rippling Blossom is a 2011 Hong Kong romantic drama series produced by TVB and starring Julian Cheung, Michael Tse, Myolie Wu, Damian Lau and Tavia Yeung.
The premiere episode aired on 7 February 2011 on TVB Jade.
</item 48>

<item 49>
Gary Oldman
He also played a lead role in Catherine Hardwicke's Red Riding Hood. Oldman voiced the role of villain Lord Shen and was nominated for an Annie Award for his
performance in Kung Fu Panda 2.
</item 49>

<item 50>
Ran Zhi
Ran Zhi, as Ran Min's oldest son, was created crown prince when he proclaimed the new state in 350 after overthrowing the Later Zhao emperor Shi Jian and
declared himself emperor. He created Ran Zhi's mother Lady Dong empress. After he was captured and executed by Former Yan's prince Murong Jun in 352, Empress
Dong tried to hold out but was eventually forced to surrender. Murong Jun created her the Lady Fengxi and created Ran Zhi the Marquess of Haibin. In 354, the
Former Yan official Song Bin (宋斌) was accused of leading a plot to have Ran Zhi made emperor, and it was said that all who were involved were executed —
implying, but not explicitly stating, that Ran Zhi was executed as well. A number of officials named Ran during the later Northern Wei Dynasty claimed descent
from Ran Min, presumably through Ran Zhi.
</item 50>

<item 51>
Liu Rushi
Liu Rushi (; 1618–1664), also known as Liu Shi, Liu Yin and Yang Yin, was a Chinese courtesan and poet in the late Ming dynasty who married Qian Qianyi at the
age of 25. She committed suicide on the death of her husband. She famously exchanged verses with Chen Zilong, and was noted for her painting.
</item 51>

<item 52>
Lijia Zhang
Lijia Zhang or Zhang Lijia (born in May 1, 1964 in Nanjing) is a writer, journalist and public speaker. She describes herself as a communicator between China
and the world and has given talks at conferences about contemporary China and lectured at many top universities including Stanford and Harvard and the
University of Sydney.
</item 52>

<item 53>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 53>

<item 54>
Zhejiang
Zhejiang is mountainous and has therefore fostered the development of many distinct local cultures. Linguistically speaking, Zhejiang is extremely diverse. Most
inhabitants of Zhejiang speak Wu, but the Wu dialects are very diverse, especially in the south, where one valley may speak a dialect completely unintelligible
to the next valley a few kilometers away. Other varieties of Chinese are spoken as well, mostly along the borders; Mandarin and Huizhou dialects are spoken on
the border with Anhui, while Min dialects are spoken on the border with Fujian. (See Hangzhou dialect, Shaoxing dialect, Ningbo dialect, Wenzhou dialect,
Taizhou dialect, Jinhua dialect, and Quzhou dialect for more information).
</item 54>

<item 55>
Return of the Kung Fu Dragon
Return of the Kung Fu Dragon (; Mandarin: Ju ma pao) is a 1976 Taiwanese film directed by Chick Lim Yu.
</item 55>

<item 56>
Consort Yujiulü
Consort Yujiulü (郁久閭椒房, personal name unknown) (died 452), formally Empress Gong (恭皇后, literally "the respectful empress"), was a consort of Tuoba Huang (Crown
Prince Jingmu), a crown prince of the Chinese/Xianbei dynasty Northern Wei. She was the mother of Emperor Wencheng.
</item 56>

<item 57>
Zhang Yaoling
Zhang Yaoling was the oldest son of his father Zhang Chonghua (Duke Jinglie) and therefore was designated his heir apparent. When Zhang Chonghua died in 353, he
succeeded Zhang Chonghua as the ruler of Former Liang (with the title Duke of Xiping), but actual power was in the hands of his uncle, Zhang Zuo the Marquess of
Changning. In early 354, Zhang Zuo, who had carried on an affair with Zhang Chonghua's mother Princess Dowager Ma, gained her support to take over as ruler, and
Zhang Yaoling was demoted to the title of Marquess of Liangning.
</item 57>

<item 58>
Latter Deposed Emperor of Liu Song
The Latter Deposed Emperor of Liu Song ((劉)宋後廢帝, also known as Emperor Houfei) (1 March 463 – 1 August 477), also known by posthumous demoted title of Prince of
Cangwu (蒼梧王), personal name Liu Yu (劉昱), courtesy name Derong (德融), nickname Huizhen (慧震), was an emperor of the Chinese dynasty Liu Song.
</item 58>

<item 59>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 59>

<item 60>
The Jade Pussycat
The Jade Pussycat is a 1977 pornographic film starring John Holmes. The plot of the film focuses on the search for a priceless jade carving from 13th century
China known as "The Jade Pussycat". The character of "Johnny Wadd" is sent to find the Jade Pussycat and find the thieves who stole the item from a museum in
Japan. During the search, Mr. Wadd is met by many lustful women. The film is set mainly in San Francisco's Chinatown.
</item 60>

<item 61>
Quagmire's Mom
``Quagmire's Mom ''Family Guy episode Glenn Quagmire and his born - again Christian mother, Crystal Episode no. Season 13 Episode 10 Directed by Greg Colton
Written by Tom Devanney Original air date February 8, 2015 (2015 - 02 - 08) Guest appearance (s) Allison Janney as Crystal Quagmire Emily Osment as Kira Episode
chronology ← Previous`` This Little Piggy'' Next → ``Encyclopedia Griffin ''Family Guy (season 13) List of Family Guy episodes
</item 61>

<item 62>
Hong Liangji
Hong Liangji (, 1746–1809), courtesy names Junzhi (君直) and Zhicun (稚存), was a Chinese scholar, statesman, political theorist, and philosopher. He was most
famous for his critical essay to the Jiaqing Emperor, which resulted in his banishment to Yili in Xinjiang. In modern times, he is best remembered for his essay
"Zhi Ping Pian" (, "On Governance and Well-being of the Empire") on population growth and its sociopolitical consequence, in which he raised many of the same
issues that were raised by Malthus writing during the same period in England.
</item 62>

<item 63>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 63>

<item 64>
Xiao Zixian
Xiao Zixian's grandfather was Xiao Daocheng (Emperor Gao of Southern Qi), and his father was Emperor Gao's second son Xiao Ni the Prince of Yuzhang.
</item 64>

<item 65>
Xen Coffee
The founder of Xen Coffee, Dixon Ip, is the first person in China to obtain certifications from both the Specialty Coffee Association of America (SCAA) and
Coffee Quality Institute (CQI) as SCAA Cupping Judge and CQI Licensed Q Grader. Xen Coffee focuses on educating the local community on coffee beyond espresso
and promoting the concept of enjoying specialty coffee from single origins.
</item 65>

<item 66>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 66>

<item 67>
Xe Kaman River
The Xe Kaman is a river of southeastern Laos. It flows through the Dong Ampham National Biodiversity Conservation Area of Attapeu Province. The river is known
to have populations of dolphins. The area is being destroyed by a dam being built on the river. The village of Ban Hin Dam lies on the river and is where boat
trips are launched.
</item 67>

<item 68>
Liu Piguang
Liu Piguang (; died 154 BC) was the ninth son of Liu Fei and grandson of Emperor Gaozu of Han. When Liu Ze, Prince of Qi, died without an heir in 165 BC,
Emperor Wen of Han divided the Qi territory in the land among the living sons of Liu Fei. In 164, Piguang was named Prince of Jinan and received part of the
former Qi land. In 154 BC, he joined the Rebellion of the Seven States initiated by Liu Pi, Prince of Wu. Piguang was defeated and killed in battle with
generals Dou Ying and Zhou Yafu. His land was returned to Han and his title was abolished.
</item 68>

<item 69>
Zig & Sharko
The series takes place on a volcanic island and revolves around an eternal war between Zig, a brown hyena, and Sharko, a large, muscular great white shark. The
cause of the war is Marina, a beautiful mermaid with red hair; Sharko is in love with Marina, while Zig wants only to eat her. Zig spends most of his time
trying to capture and eat Marina, and is frequently seen tricking her into lying down on a giant submarine sandwich roll prepared with veggies and condiments.
He concocts more elaborate schemes reminiscent of Wile E. Coyote, but like the coyote's, these are always foiled by Sharko, bad luck, or both, and often result
in his grievous bodily injury. Zig is a native of Africa and arrived at the island as a baby in a shipwreck or plane wreck.
</item 69>

<item 70>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 70>

<item 71>
Marquis Xi of Cai
Marquis Xi of Cai (蔡釐侯) (died 761 BC), given name Suǒshi (所事), was the eight ruler of the State of Cai from 809 BC to 761 BC. He was the only known son of
Marquis Yi of Cai (蔡夷侯), his predecessor. His reign lasted for 48 years, the longest reign in Cai history. He was succeeded by his son.
</item 71>

<item 72>
Biff, the Michigan Wolverine
BLUE, the Wolverine was a live wolverine who served as a team mascot at University of Michigan Wolverines football games and was later kept in a small zoo at
the University of Michigan in the 1920s and 1930s. In the mid-1920s, before the acquisition of a live wolverine, the University of Michigan used a mounted and
stuffed wolverine, also named ``Biff '', as the team mascot.
</item 72>

<item 73>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 73>

<item 74>
The Mother (How I Met Your Mother)
The story of how Ted met The Mother is the framing device behind the series; many facts about her are revealed throughout the series, including the fact that
Ted once unwittingly owned her umbrella before accidentally leaving it behind in her apartment. Ted and The Mother meet at the Farhampton train station
following Barney Stinson and Robin Scherbatsky's wedding; this scene is shown in ``Last Forever '', the series finale. The Mother's death from an unspecified
terminal illness in 2024, also revealed in the series finale, received a mixed reaction from fans.
</item 74>

<item 75>
Inju: The Beast in the Shadow
Inju: The Beast in the Shadow (French: Inju, la bête dans l'ombre) is a 2008 film by Barbet Schroeder. The film stars Benoît Magimel and Lika Minamoto and was
filmed on location in Tokyo.
</item 75>

<item 76>
Qi Jinli
Qi Jinli (; born September 1959) is a Chinese politician who spent most of his career in Henan province. As of December 2014 he was under investigation by the
Communist Party's anti-corruption agency. Previously he served as the Communist Party Secretary of Kaifeng, Deputy Communist Party Secretary and Vice-Mayor of
Luohe, and Deputy Communist Party Secretary of Zhengzhou.
</item 76>

<item 77>
Liu Ju
Liu Ju (; 128–91 BC), formally known as Crown Prince Wei (衛太子) and posthumously as Crown Prince Li (戾太子, literally "the Unrepentant Crown Prince") was a Western
Han Dynasty crown prince. He was the eldest son and the heir apparent to his father, Emperor Wu of Han, until his death at age 38 during the political turmoil
in 91 BC. Contrary to his less-than-flattering posthumous name, Liu Ju was generally regarded by historians as a well-mannered, benevolent, morally upright man
who, by circumstances out of his control, was forced into an uprising against his father's army and died as a consequence of the rebellion.
</item 77>

<item 78>
Boxer from Shantung
The Boxer from Shantung is a 1972 Hong Kong kung fu film directed by Chang Cheh and Pao Hsueh-li, and starring Chen Kuan-tai, Ching Li and guest stars David
Chiang.
</item 78>

<item 79>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 79>

<item 80>
Twin of Brothers
Twin of Brothers is a 2004 Hong Kong television series based on the novel of the same Chinese title by Wong Yee. It was broadcast on TVB.
</item 80>

<item 81>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 81>

<item 82>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 82>

<item 83>
Log Lady
Margaret Lanterman (née Coulson), better known as the Log Lady, is a character in the television series Twin Peaks (1990 -- 1991), created by Mark Frost and
David Lynch. She is played by Catherine E. Coulson and appeared in both seasons of the show, the prequel film Twin Peaks: Fire Walk with Me, and the 2017
revival series.
</item 83>

<item 84>
Madagascar (2005 film)
Jada Pinkett Smith as Gloria, a strong, confident, but sweet hippopotamus. McGrath said that they found all these traits in Pinkett Smith's voice, when they
listened to her.
</item 84>

<item 85>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 85>

<item 86>
Princess Pingyi
It is not known when she was born to Yuan Dan (元亶) the Prince of Qinghe, a grandson of Emperor Xiaowen, but what is known is that during the reign of Emperor
Xiaowu (532-535), she was created the Princess Pingyi. In 534, Emperor Xiaowu, seeking to escape the grasp of Gao Huan, fled west from the capital Luoyang to
the domain of the independent general Yuwen Tai. Gao Huan subsequently made her brother Yuan Shanjian emperor (as Emperor Xiaojing), signifying a division of
Northern Wei into Eastern Wei (with Emperor Xiaojing as emperor) and Western Wei (with Emperor Xiaowu as emperor). She was subsequently given to Gao Huan's son
Gao Cheng as his wife, although the date of the marriage is not known.
</item 86>

<item 87>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 87>

<item 88>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 88>

<item 89>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 89>

<item 90>
The Adventures of Milo and Otis
The film opens in 1986 on Nippon Farm with a mother cat named Moth Ari who has given birth to kittens. One of the kittens is named Milo (``Chatran ''(チャトラン,
Chatoran) in the Japanese version), and has a habit of being too curious and getting himself into trouble. He finds a pug - nosed pug puppy named Otis (``
Poosky'' (プー助, Pūsuke) in the Japanese version), and they soon become friends. When Milo is playing inside a box floating in the river, he accidentally drifts
downstream. Otis runs after Milo. Milo goes on many adventures, escaping one incident after another.
</item 90>

<item 91>
Indotyphlops braminus
This species is parthenogenetic and all specimens collected so far have been female. They lay eggs or may bear live young. Up to eight offspring are produced -
all female and all genetically identical.
</item 91>

<item 92>
Ye Rongguang
Ye Rongguang (; born October 3, 1963 in Wenzhou, Zhejiang) is a retired Chinese chess Grandmaster, who in 1990, became the first ever Chinese player to gain the
Grandmaster title. He was for more than ten years the coach of women's world chess champion Zhu Chen. He lives in the Netherlands, and was appointed
Vice-Chairman of the Netherlands Chinese Photographic Society.
</item 92>

<item 93>
Yang Meng
Yang Meng was the third son of Yang Xingmi, a major warlord at the end of Tang Dynasty as the military governor ("Jiedushi") of Huainan Circuit (淮南,
headquartered in modern Yangzhou, Jiangsu). It is not known when he was born, although his immediately older brother Yang Longyan was born in 897 and his
immediately younger brother Yang Pu was born in 900, placing a timeframe on his birth date. His mother's name was not recorded in history.
</item 93>

<item 94>
Beautiful Trio
Beautiful Trio (大女人·小女人) is a Chinese language drama broadcast on Singapore's largest television network, MediaCorp TV Channel 8. The show was filmed in 2003
but broadcast in 2004. It stars Huang Biren , Ivy Lee , Stella Huang & Zhang Yaodong as the casts of the series.
</item 94>

<item 95>
Tang dynasty
Zhu Wen, originally a salt smuggler who had served under the rebel Huang Chao, surrendered to Tang forces. By helping to defeat Huang, he was renamed Zhu
Quanzhong and granted a series of rapid military promotions to military governor of Xuanwu Circuit. Zhu later conquered many circuits and became the most
powerful warlord. In 903 he controlled the imperial court and forced Emperor Zhaozong of Tang moved the capital to Luoyang, preparing to take the throne
himself. In 904 Zhu assassinated Emperor Zhaozong to replace him with the emperor's young son Emperor Ai of Tang. In 905 Zhu executed 9 brothers of Emperor Ai
as well as many officials and Empress Dowager He. In 907 the Tang dynasty was ended when Zhu deposed the Emperor Ai and took the throne for himself (known
posthumously as Emperor Taizu of Later Liang). He established the Later Liang, which inaugurated the Five Dynasties and Ten Kingdoms period. A year later Zhu
had the deposed Emperor Ai poisoned to death.
</item 95>

<item 96>
Ko Yong-hui
Ko Yong-hui (; 26 June 1952 – 13 August 2004), also spelled Ko Young-hee, was the North Korean supreme leader Kim Jong-il's consort and the mother of North
Korea's current leader, Kim Jong-un. Within North Korea she is only referred to by titles, such as "The Respected Mother who is the Most Faithful and Loyal
'Subject' to the Dear Leader Comrade Supreme Commander", "The Mother of Pyongyang", and "The Mother of Great Songun Korea."
</item 96>

<item 97>
Wang Shen'ai
Wang Shen'ai was the daughter of the official Wang Xianzhi, the son of the famed official and calligrapher Wang Xizhi. Her mother Princess Xin'an was the
daughter of Emperor Jianwen, making her and her husband cousins. In 396, while he was still crown prince under his father Emperor Xiaowu, they married, and she
became crown empress. She was 12, and he was 14. As he was described to be so developmentally disabled that he could not speak or dress himself, or express
whether he was full or hungry, it was unlikely that their marriage was consummated; in any case, they had no children. Later that year, after Emperor Xiaowu was
killed by his concubine Honoured Lady Zhang after humiliating her, Emperor An became emperor. In 397, she was created empress.
</item 97>

<item 98>
Liu Yin (Han Zhao)
Liu Yin (劉胤) (died 329), courtesy name Yisun (義孫), was an imperial prince of the Chinese/Xiongnu state Han Zhao, who, following his father Liu Yao's capture by
rival Later Zhao, tried to maintain the state with his brother, the crown prince Liu Xi, but was unsuccessful and killed by Later Zhao.
</item 98>

<item 99>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 99>

<item 100>
Gir National Park
Among the smaller mammals, porcupine and hare are common, but the pangolin is rare. The reptiles are represented by the mugger crocodile, tortoise and monitor
lizard which inhabit the sanctuary's bodies of water. Snakes are found in the bush and forest. Pythons are sighted at times along the stream banks. Gir has been
used by the Gujarat State Forest Department which formed the Indian Crocodile Conservation Project in 1977 and released close to 1000 marsh crocodiles into Lake
Kamaleshwar and other small bodies of water in and around Gir.
</item 100>
=== END ITEM id=15496d342b3deff6 ===
