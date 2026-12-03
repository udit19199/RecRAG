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

=== ITEM id=e1ff73d5a54a03af ===
Gold sentences and facts:
Sentence 0: Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander and Mexican traditions, with few remaining indigenous pre-Hispanic customs. These influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games (such as batu, chonka, estuleks, and bayogu), songs and fashion. During Spanish colonial rule (1668–1898) the majority of the population was converted to Roman Catholicism and religious festivities such as Easter and Christmas became widespread. Post-contact Chamorro cuisine is largely based on corn, and includes tortillas, tamales, atole and chilaquiles, which are a clear influence from Spanish trade between Mesoamerica and Asia. The modern Chamorro language is a Malayo-Polynesian language with much Spanish and Filipino influence. Many Chamorros also have Spanish surnames because of their conversion to Roman Catholic Christianity and the adoption of names from the Catálogo alfabético de apellidos, a phenomenon also common to the Philippines.
  Fact 0.0: Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander and Mexican traditions.
  Fact 0.1: Post-European-contact Chamorro culture has few remaining indigenous pre-Hispanic customs.
  Fact 0.2: Post-European-contact Chamorro influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games, songs and fashion.
  Fact 0.3: The Chamorro games include batu, chonka, estuleks, and bayogu.
  Fact 0.4: During Spanish colonial rule (1668–1898), the majority of the population was converted to Roman Catholicism.
  Fact 0.5: Religious festivities such as Easter and Christmas became widespread during Spanish colonial rule (1668–1898).
  Fact 0.6: Post-contact Chamorro cuisine is largely based on corn.
  Fact 0.7: Post-contact Chamorro cuisine includes tortillas, tamales, atole and chilaquiles.
  Fact 0.8: Tortillas, tamales, atole and chilaquiles are a clear influence from Spanish trade between Mesoamerica and Asia.
  Fact 0.9: The modern Chamorro language is a Malayo-Polynesian language.
  Fact 0.10: The modern Chamorro language has much Spanish and Filipino influence.
  Fact 0.11: Many Chamorros have Spanish surnames.
  Fact 0.12: Many Chamorros have Spanish surnames because of their conversion to Roman Catholic Christianity.
  Fact 0.13: Many Chamorros have Spanish surnames because of the adoption of names from the Catálogo alfabético de apellidos.
  Fact 0.14: The adoption of names from the Catálogo alfabético de apellidos is a phenomenon also common to the Philippines.
Sentence 1: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
  Fact 1.0: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity.
  Fact 1.1: The Catholic Church has fused some aspects of local culture into its services.
  Fact 1.2: The singing of hymns during services has developed into a local and traditional way of singing.
  Fact 1.3: The local traditional way of singing hymns is a repetitive call and response style.
  Fact 1.4: The local traditional way of singing hymns is in Sesotho, the indigenous language.
  Fact 1.5: The local traditional way of singing hymns is in English.
  Fact 1.6: In addition, priests are seen dressed in local dress during services.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There had been significant earlier attempts to reform the Catholic Church before Luther.
  Fact 2.1: Jan Hus made an earlier attempt to reform the Catholic Church.
  Fact 2.2: Peter Waldo made an earlier attempt to reform the Catholic Church.
  Fact 2.3: John Wycliffe made an earlier attempt to reform the Catholic Church.
  Fact 2.4: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.5: Luther criticised the sale of indulgences.
  Fact 2.6: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.7: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.8: The Protestant Reformation incorporated doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.9: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.10: The core motivation behind these doctrinal changes was theological.
  Fact 2.11: Many other factors played a part in the Reformation.
  Fact 2.12: The rise of nationalism was one of the other factors in the Reformation.
  Fact 2.13: The Western Schism, which eroded loyalty to the Papacy, was one of the other factors in the Reformation.
  Fact 2.14: The perceived corruption of the Roman Curia was one of the other factors in the Reformation.
  Fact 2.15: The impact of humanism was one of the other factors in the Reformation.
  Fact 2.16: The new learning of the Renaissance, which questioned much traditional thought, was one of the other factors in the Reformation.
Sentence 3: Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her role in helping to define Protestant family life and setting the tone for clergy marriages.
  Fact 3.0: Katharina von Bora was born on 29 January 1499.
  Fact 3.1: Katharina von Bora died on 20 December 1552.
  Fact 3.2: After her wedding, Katharina von Bora was known as Katharina Luther.
  Fact 3.3: Katharina Luther was also referred to as 'die Lutherin' ('the Lutheress').
  Fact 3.4: Katharina von Bora was the wife of Martin Luther.
  Fact 3.5: Martin Luther was a German reformer.
  Fact 3.6: Martin Luther was a seminal figure of the Protestant Reformation.
  Fact 3.7: Little is known about Katharina von Bora beyond what is found in the writings of Luther and some of his contemporaries.
  Fact 3.8: Katharina von Bora is often considered one of the most important participants in the Reformation.
  Fact 3.9: Katharina von Bora helped define Protestant family life.
  Fact 3.10: Katharina von Bora set the tone for clergy marriages.

Retrieved items:
<item 1>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 1>

<item 2>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 2>

<item 3>
Guam
Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander and Mexican traditions, with few remaining
indigenous pre-Hispanic customs. These influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games (such as batu,
chonka, estuleks, and bayogu), songs and fashion. During Spanish colonial rule (1668–1898) the majority of the population was converted to Roman Catholicism and
religious festivities such as Easter and Christmas became widespread. Post-contact Chamorro cuisine is largely based on corn, and includes tortillas, tamales,
atole and chilaquiles, which are a clear influence from Spanish trade between Mesoamerica and Asia. The modern Chamorro language is a Malayo-Polynesian language
with much Spanish and Filipino influence. Many Chamorros also have Spanish surnames because of their conversion to Roman Catholic Christianity and the adoption
of names from the Catálogo alfabético de apellidos, a phenomenon also common to the Philippines.
</item 3>

<item 4>
Samoa
Some Samoans are spiritual and religious, and have subtly adapted the dominant religion of Christianity to 'fit in' with fa'a Samoa and vice versa. As such,
ancient beliefs continue to co-exist side-by-side with Christianity, particularly in regard to the traditional customs and rituals of fa'a Samoa. The Samoan
culture is centred around the principle of vāfealoa'i, the relationships between people. These relationships are based on respect, or fa'aaloalo. When
Christianity was introduced in Samoa, most Samoan people converted. Currently 98% of the population identify themselves as Christian.
</item 4>

<item 5>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 5>

<item 6>
Baptists
During the Protestant Reformation, the Church of England (Anglicans) separated from the Roman Catholic Church. There were some Christians who were not content
with the achievements of the mainstream Protestant Reformation. There also were Christians who were disappointed that the Church of England had not made
corrections of what some considered to be errors and abuses. Of those most critical of the Church's direction, some chose to stay and try to make constructive
changes from within the Anglican Church. They became known as "Puritans" and are described by Gourley as cousins of the English Separatists. Others decided they
must leave the Church because of their dissatisfaction and became known as the Separatists.
</item 6>

<item 7>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 7>

<item 8>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 8>

<item 9>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 9>

<item 10>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 10>
=== END ITEM id=e1ff73d5a54a03af ===

=== ITEM id=4b6196a6b2107111 ===
Gold sentences and facts:
Sentence 0: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 0.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 0.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 0.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
Sentence 1: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 1.0: That Dam (Lao ທາດດຳ) means Black Stupa.
  Fact 1.1: That Dam is a large stupa located in Vientiane, Laos.
  Fact 1.2: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 1.3: The seven-headed nāga is believed to have tried to protect Laotians from an invasion by the Siamese army in 1827.
Sentence 2: There are many Hokkien speakers among overseas Chinese in Southeast Asia as well as in the United States. Many ethnic Han Chinese emigrants to the region were Hoklo from southern Fujian, and brought the language to what is now Burma (Myanmar), Indonesia (the former Dutch East Indies) and present day Malaysia and Singapore (formerly Malaya and the British Straits Settlements). Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy. Hokkien is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines, among which is known locally as Lan-nang or Lán-lâng-oē ("Our people’s language"). Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.[citation needed]
  Fact 2.0: There are many Hokkien speakers among overseas Chinese in Southeast Asia.
  Fact 2.1: There are many Hokkien speakers among overseas Chinese in the United States.
  Fact 2.2: Many ethnic Han Chinese emigrants to the region were Hoklo from southern Fujian.
  Fact 2.3: The Hoklo emigrants brought the Hokkien language to what is now Burma (Myanmar).
  Fact 2.4: The Hoklo emigrants brought the Hokkien language to Indonesia (the former Dutch East Indies).
  Fact 2.5: The Hoklo emigrants brought the Hokkien language to present day Malaysia and Singapore (formerly Malaya and the British Straits Settlements).
  Fact 2.6: Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy.
  Fact 2.7: Hokkien is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines.
  Fact 2.8: Among the Chinese Filipino, Hokkien is known locally as Lan-nang or Lán-lâng-oē, meaning 'Our people's language'.
  Fact 2.9: Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar is also known as Burma.
  Fact 3.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 3.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.4: Myanmar lies to the southeast of the Himalayas.
  Fact 3.5: The Bay of Bengal is to the west of Myanmar.
  Fact 3.6: The Andaman Sea is to the south of Myanmar.
  Fact 3.7: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Hokkien
There are many Hokkien speakers among overseas Chinese in Southeast Asia as well as in the United States. Many ethnic Han Chinese emigrants to the region were
Hoklo from southern Fujian, and brought the language to what is now Burma (Myanmar), Indonesia (the former Dutch East Indies) and present day Malaysia and
Singapore (formerly Malaya and the British Straits Settlements). Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy. Hokkien
is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines, among which is known locally as Lan-nang or Lán-lâng-oē ("Our
people’s language"). Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.[citation needed]
</item 1>

<item 2>
Hokkien
In 677 (during the reign of Emperor Gaozong), Chen Zheng (陳政), together with his son Chen Yuanguang (陳元光), led a military expedition to pacify the rebellion in
Fujian. They settled in Zhangzhou and brought the Middle Chinese phonology of northern China during the 7th century into Zhangzhou; In 885, (during the reign of
Emperor Xizong of Tang), the two brothers Wang Chao (王潮) and Wang Shenzhi (王審知), led a military expedition force to pacify the Huang Chao rebellion. They
brought the Middle Chinese phonology commonly spoken in Northern China into Zhangzhou. These two waves of migrations from the north generally brought the
language of northern Middle Chinese into the Fujian region. This then gradually evolved into the Zhangzhou dialect.
</item 2>

<item 3>
Hokkien
Quite a few words from the variety of Old Chinese spoken in the state of Wu (where the ancestral language of Min and Wu dialect families originated and which
was likely influenced by the Chinese spoken in the state of Chu which itself was not founded by Chinese speakers),[citation needed] and later words from Middle
Chinese as well, have retained the original meanings in Hokkien, while many of their counterparts in Mandarin Chinese have either fallen out of daily use, have
been substituted with other words (some of which are borrowed from other languages while others are new developments), or have developed newer meanings. The
same may be said of Hokkien as well, since some lexical meaning evolved in step with Mandarin while others are wholly innovative developments.
</item 3>

<item 4>
Huang (surname)
Huang or Hwang or Hoang Chinese character representing Huang Romanization Huáng (Mandarin) Hwang (Korean) Huỳnh or Hoàng (Vietnamese) Oey or Ung (Hokkien and
Teochew) Uy (Hokkien: Philippines) Ooi or Hûin (Hakka) Waan (Shanghainese) Wong (Cantonese) Wee (Hainanese) OENG or EUNG (Cambodia) Language (s) Chinese Origin
Region of origin China Meaning Huang Kingdom or Yellow
</item 4>

<item 5>
Hokkien
Xiamen dialect, sometimes known as Amoy, is the main dialect spoken in the Chinese city of Xiamen and its surrounding regions of Tong'an and Xiang'an, both of
which are now included in the Greater Xiamen area. This dialect developed in the late Ming dynasty when Xiamen was increasingly taking over Quanzhou's position
as the main port of trade in southeastern China. Quanzhou traders began travelling southwards to Xiamen to carry on their businesses while Zhangzhou peasants
began traveling northwards to Xiamen in search of job opportunities. It is at this time when a need for a common language arose. The Quanzhou and Zhangzhou
varieties are similar in many ways (as can be seen from the common place of Henan Luoyang where they originated), but due to differences in accents,
communication can be a problem. Quanzhou businessmen considered their speech to be the prestige accent and considered Zhangzhou's to be a village dialect. Over
the centuries, dialect leveling occurred and the two speeches mixed to produce the Amoy dialect.
</item 5>

<item 6>
Beijing dialect
The Beijing dialect (simplified Chinese: 北京话; traditional Chinese: 北京話; pinyin: Běijīnghuà), also known as Pekingese, is the prestige dialect of Mandarin spoken
in the urban area of Beijing, China. It is the phonological basis of Standard Chinese, which is the official language in the People's Republic of China and
Republic of China and one of the official languages in Singapore.
</item 6>

<item 7>
Zhejiang
Zhejiang is mountainous and has therefore fostered the development of many distinct local cultures. Linguistically speaking, Zhejiang is extremely diverse. Most
inhabitants of Zhejiang speak Wu, but the Wu dialects are very diverse, especially in the south, where one valley may speak a dialect completely unintelligible
to the next valley a few kilometers away. Other varieties of Chinese are spoken as well, mostly along the borders; Mandarin and Huizhou dialects are spoken on
the border with Anhui, while Min dialects are spoken on the border with Fujian. (See Hangzhou dialect, Shaoxing dialect, Ningbo dialect, Wenzhou dialect,
Taizhou dialect, Jinhua dialect, and Quzhou dialect for more information).
</item 7>

<item 8>
Hokkien
In the 1990s, marked by the liberalization of language development and mother tongue movement in Taiwan, Taiwanese Hokkien had undergone a fast pace in its
development. In 1993, Taiwan became the first region in the world to implement the teaching of Taiwanese Hokkien in Taiwanese schools. In 2001, the local
Taiwanese language program was further extended to all schools in Taiwan, and Taiwanese Hokkien became one of the compulsory local Taiwanese languages to be
learned in schools. The mother tongue movement in Taiwan even influenced Xiamen (Amoy) to the point that in 2010, Xiamen also began to implement the teaching of
Hokkien dialect in its schools. In 2007, the Ministry of Education in Taiwan also completed the standardization of Chinese characters used for writing Hokkien
and developed Tai-lo as the standard Hokkien pronunciation and romanization guide. A number of universities in Taiwan also offer Hokkien degree courses for
training Hokkien-fluent talents to work for the Hokkien media industry and education. Taiwan also has its own Hokkien literary and cultural circles whereby
Hokkien poets and writers compose poetry or literature in Hokkien on a regular basis.
</item 8>

<item 9>
Hokkien
Hokkien /hɒˈkiɛn/ (traditional Chinese: 福建話; simplified Chinese: 福建话; pinyin: Fújiànhuà; Pe̍h-ōe-jī: Hok-kiàn oē) or Quanzhang (Quanzhou–Zhangzhou /
Chinchew–Changchew; BP: Zuánziū–Ziāngziū) is a group of mutually intelligible Min Nan Chinese dialects spoken throughout Southeast Asia, Taiwan, and by many
other overseas Chinese. Hokkien originated from a dialect in southern Fujian. It is closely related to the Teochew, though mutual comprehension is difficult,
and is somewhat more distantly related to Hainanese. Besides Hokkien, there are also other Min and Hakka dialects in Fujian province, most of which are not
mutually intelligible with Hokkien.
</item 9>

<item 10>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 10>
=== END ITEM id=4b6196a6b2107111 ===
