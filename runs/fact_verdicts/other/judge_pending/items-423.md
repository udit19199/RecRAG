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

=== ITEM id=931d4892f1aa43cf ===
Gold sentences and facts:
Sentence 0: In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant baiting and jeering by the local people .
  Fact 0.0: In Moulmein, the narrator is a police officer.
  Fact 0.1: The narrator is Orwell.
  Fact 0.2: Orwell writes in the first person.
  Fact 0.3: The narrator is a police officer during a period of intense anti-European sentiment.
  Fact 0.4: The narrator's intellectual sympathies lie with the Burmese.
  Fact 0.5: The narrator's official role makes him a symbol of the oppressive imperial power.
  Fact 0.6: The narrator is subjected to constant baiting and jeering by the local people.
  Fact 0.7: The narrator is subjected to this baiting because of his role as a symbol of imperial power.
Sentence 1: The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own freedom that he destroys . ''
  Fact 1.0: The essay describes the experience of the English narrator.
  Fact 1.1: The narrator is possibly Orwell himself.
  Fact 1.2: The narrator is called upon to shoot an aggressive elephant.
  Fact 1.3: The narrator is working as a police officer in Burma when he is called upon to shoot the elephant.
  Fact 1.4: The locals expect the narrator to shoot the elephant.
  Fact 1.5: The narrator shoots the elephant against his better judgment.
  Fact 1.6: The narrator's anguish is increased by the elephant's slow and painful death.
  Fact 1.7: The story is regarded as a metaphor for British imperialism.
  Fact 1.8: The story is regarded as a metaphor for Orwell's view that when the white man turns tyrant it is his own freedom that he destroys.

Retrieved items:
<item 1>
Shooting an Elephant
After inquiring as to the elephant 's behavior and delaying for some time , he shoots the elephant several times , wounding it but unable to kill it . The
narrator then leaves the beast , unable to be in its presence as it continues to suffer . He later learns that it was stripped , nearly to the bone , within
hours . His elderly colleagues agree that killing the elephant was the best thing to do , but the younger ones believe that it was worth more than the Indian it
killed . The narrator then wonders if they will ever understand that he did it `` solely to avoid looking a fool . '' Themes ( edit ) Imperialism ( edit ) An
anti-imperialist writer , Orwell promotes the idea that , through imperialism , both conqueror and conquered are destroyed . Orwell clearly states his
displeasure with colonial Britain : `` I had already made up my mind that imperialism was an evil thing ... I was all for the Burmese and all against their
oppressors , the British . '' The narrator perceives that the conqueror is not in control , but it is rather the will of the people that governs his actions .
</item 1>

<item 2>
Shooting an Elephant
Although it is not the narrator 's wish to shoot the elephant , and even though he holds a weapon far beyond the technological capabilities of the natives , his
will is not his own and , due to their expectation , he realises that he must shoot the elephant ; `` I was only an absurd puppet pushed to and fro by the will
of those yellow faces behind . '' Reflectively , the narrator realises that being forced to impose strict laws and to shoot the elephant -- he states his
feelings against the act , but submits after comprehending he `` had got to shoot the elephant '' -- illustrates an inherent problem of hegemony : `` when the
white man turns tyrant it is his own freedom that he destroys . '' By enforcing the strict British rule , he is forfeiting his freedom while concurrently
oppressing the Burmese . Conqueror and conquered ( edit ) The narrator 's situation throughout the essay is one of little prospect or prominence . He comments
on how , even though he is of the ruling class , he finds himself either largely ignored by the Burmese people or hated .
</item 2>

<item 3>
Shooting an Elephant
As ruler , he notes that it is his duty to appear resolute , with his word being final . I perceived in this moment that when the white man turns tyrant it is
his own freedom that he destroys . He becomes a sort of hollow , posing dummy , the conventionalized figure of a sahib . For it is the condition of his rule
that he shall spend his life in trying to impress the `` natives , '' and so in every crisis he has got to do what the `` natives '' expect of him . He wears a
mask , and his face grows to fit it . I had got to shoot the elephant . I had committed myself to doing it when I sent for the rifle . A sahib has got to act
like a sahib ; he has got to appear resolute , to know his own mind and do definite things . To come all that way , rifle in hand , with two thousand people
marching at my heels , and then to trail feebly away , having done nothing -- no , that was impossible . The crowd would laugh at me . And my whole life , every
white man 's life in the East , was one long struggle not to be laughed at .
</item 3>

<item 4>
Shooting an Elephant
`` Moulmein used to be full of elephants ... '' ( employed to ) haul logs in the timber firms . `` Ordinary tamed elephants have been part of Burmese life for
centuries , ... the rare and revered white elephant , is believed in Buddhist legend to be a symbol of purity and power . '' By the time Orwell moved to
Moulmein , in 1926 , `` ... he was most probably ambivalent about the colonial state of which he was a part . The Kipling - inspired romance of the Raj had been
worn thin by the daily realities of his job in which , ... he witnessed ' the dirty work of Empire at close quarters ' . '' Orwell writes how he was trapped
between his own resentment towards the Empire and the Burmese people 's resentment towards him . As a member of the ruling power , he is cornered into doing
what the `` natives '' expect of him : `` He wears a mask , and his face grows to fit it . '' `` Events ( edit ) A passport photo of Orwell , taken during his
time in the Burmese police force .
</item 4>

<item 5>
Shooting an Elephant
Shooting an elephant - wikipedia Shooting an elephant Jump to : navigation , search `` Shooting an Elephant '' Cover of first anthology publication Author
George Orwell Country United Kingdom Genre ( s ) Unknown whether fiction or non-fiction Published in New Writing Publication date 1936 `` Shooting an Elephant
'' is an essay by George Orwell , first published in the literary magazine New Writing in late 1936 and broadcast by the BBC Home Service on 12 October 1948 .
The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police
officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and
painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own
freedom that he destroys . '' Orwell spent some of his life in Burma in a position akin to that of the narrator , but the degree to which his account is
autobiographical is disputed , with no conclusive evidence to prove it to be fact or fiction .
</item 5>

<item 6>
Shooting an Elephant
Retrieved 2011 - 10 - 08 . Jump up ^ `` Orwell still matters : Shooting an Elephant '' . rogalinski.com.pl -- Journalist blog . July 22 , 2011 . Archived from
the original on May 19 , 2012 . Retrieved 2011 - 10 - 02 . ^ Jump up to : `` Staloysius : Shooting an Elephant analysis '' . Archived from the original on 2012
- 04 - 06 . Retrieved 2011 - 10 - 08 . Jump up ^ `` Oppapers : Shooting an Elephant analysis '' . Retrieved 2011 - 10 - 10 . Jump up ^ `` Shooting an Elephant
'' . IMDb . September 9 , 2014 . Retrieved February 21 , 2015 . Further reading ( edit ) Shooting an Elephant `` Audio Version of Shooting an Elephant '' Audio
version of `` Shooting an Elephant '' read by Patrick E. McLean Orwell , George ( 1968 ) ( 1958 ) . Selected Writings . Heinemann Educational Books .
</item 6>

<item 7>
Shooting an Elephant
The essay finishes with him wondering if they will even understand his motive for having killed the elephant as he merely wished to salvage his pride .
Conscience ( edit ) The narrator 's conscience plagues him greatly as he finds himself trapped between the `` hatred of the empire ( he ) served '' and his ``
rage against the evil - spirited little beasts who tried to make ( his ) job impossible . '' He claims that he is `` all for the Burmese and all against the
British '' and goes on to say that `` feelings like these are the normal by - products of imperialism ; ask any Anglo - Indian official , if you can catch him
off duty . '' This creates a sense of empathy from the imperialists for the natives , but as they treat their conquerors badly , they start to feel less guilty
and so treat them badly once more . Film adaptation ( edit ) In 2015 , `` Shooting an Elephant '' was adapted into a short film by director Juan Pablo Rothie
and Academy Award nominated writer Alec Sokolow . The film was shot entirely on location in Nepal starring Barry Sloane as Eric Blair . Fact or fiction ( edit )
The degree to which the story is fiction has been disputed .
</item 7>

<item 8>
Shooting an Elephant
Fact or fiction ( edit ) The degree to which the story is fiction has been disputed . In his biography of Orwell , George Orwell : A Life , Bernard Crick cast
doubt on the idea that Orwell himself actually shot an elephant . No independent account of Orwell 's actions has been found and there was no official record of
the incident , which was unusual considering the destruction of valuable property . Peter Davison , the editor of Orwell 's Complete Works , includes an
interview with George Stuart , a contemporary of Orwell in Burma , who said that Orwell was transferred to Kathar as punishment for shooting an elephant . `` An
elephant was considered a valuable asset to any timber firm ... and Orwell would have been severely reprimanded for such unnecessary slaughter . It was not long
after the incident that he was transferred from Moulmein to a quiet post in Upper Burma called Katha . '' Davison also includes in the complete works a news
item from the Rangoon Gazette , March 22 , 1926 which describes a Major E.C. Kenny shooting an elephant in similar circumstances .
</item 8>

<item 9>
Shooting an Elephant
In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his
intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant
baiting and jeering by the local people . After receiving a call regarding a normally tame elephant 's rampage , the narrator , armed with a . 44 caliber
Winchester rifle and riding on a pony , goes to the town where the elephant has been seen . Entering one of the poorest quarters , he receives conflicting
reports and contemplates leaving , thinking the incident is a hoax . The narrator then sees a village woman chasing away children who are looking at the corpse
of an Indian whom the elephant has trampled and killed . He sends an order to bring an elephant rifle and , followed by a group of roughly a few thousand people
, heads toward the paddy field where the elephant has rested in its tracks . Although he does not want to kill the elephant now that it seems peaceful , the
narrator feels pressured by the demand of the crowd for the act to be carried out .
</item 9>

<item 10>
Shooting an Elephant
He remarks in the first sentence , `` I was hated by large numbers of people -- the only time in my life that I have been important enough for this to happen to
me . '' Only with the expectation of a killing do the locals find him `` momentarily worth watching . '' He describes how , as a police officer , he was often a
target for mockery from the locals , as was any European who provided an easy target . In contrast to his description of the natives as `` little beasts '' ,
the narrator labels the elephant as a `` great beast '' , suggesting he holds it in higher esteem than the locals . This is somewhat paradoxical , however , as
the narrator 's own job is demeaning and forces him to see `` the dirty work of the Empire at close quarters '' . The narrator singles out `` Buddhist priests
'' -- persons synonymous with peace and goodwill -- to be `` the worst of all '' and comments on how he would gladly `` drive a bayonet into a Buddhist priest
's guts '' . Having killed the elephant , the narrator considers how he was glad it killed the `` coolie '' as that gave him full legal backing .
</item 10>
=== END ITEM id=931d4892f1aa43cf ===

=== ITEM id=895ed5856e6cf592 ===
Gold sentences and facts:
Sentence 0: The Wire Fox Terrier is a breed of dog, one of many terrier breeds.
  Fact 0.0: The Wire Fox Terrier is a breed of dog.
  Fact 0.1: The Wire Fox Terrier is one of many terrier breeds.
Sentence 1: The West Siberian Laika or "WSL", is a breed of hunting dog and a breed of spitz type.
  Fact 1.0: The West Siberian Laika, also called WSL, is a breed of hunting dog.
  Fact 1.1: The West Siberian Laika, also called WSL, is a breed of spitz type.

Retrieved items:
<item 1>
German Spitz
German Spitz is used to refer to both a breed of dog and category or type of dog.

 Several modern breeds have been developed from the German Spitz, and are either registered as separate breeds or as varieties of German Spitz.

 All the "German Spitz type" dogs are dogs of the Spitz type of German origin.

 The Großspitz, Mittelspitz, and Kleinspitz breeds of "German Spitz type" are also called the German Spitz in English.
</item 1>

<item 2>
Bulldog
The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.

 Other scent-hound breeds include the Small Greek Domestic Dog, Irish Wolfhound, Bluetick Coonhound, Finnish Lapphund, and the Basset Hound.

 The Bulldog is a muscular, hefty dog with a wrinkled face and a distinctive pushed-in nose.

 The American Kennel Club (AKC), The Kennel Club (UK), and the United Kennel Club (UKC) oversee breeding records.

 Bulldogs were the fourth most popular purebreed in the US in 2007 according to the American Kennel Club.
</item 2>

<item 3>
Pomeranian (dog)
The Pomeranian (often known as a Pom or Pom Pom) is a breed of dog of the Spitz type that is named for the Pomerania region in Germany and Poland in Central
Europe.

 Classed as a toy dog breed because of its small size, the Pomeranian is descended from the larger Spitz type dogs, specifically the German Spitz.

 It has been determined by the Fédération Cynologique Internationale to be part of the German Spitz breed; and in many countries, they are known as the
Zwergspitz ("Dwarf-Spitz").
</item 3>

<item 4>
Old Jock
Old Jock (1859–1871), was a Fox Terrier famous during the late 19th and early 20th centuries.

 A mostly white dog, he ran briefly with a hunting kennel before becoming a show dog, most notably with a victory at the show which popularised the Fox Terrier.

 His main show rivalry was with a dog named Tartar, and along with a dog named Trap, the three were popular sires of the Fox Terrier breed.

 He was also involved in the early formation of the Jack Russell Terrier and the Dandie Dinmont Terrier breeds.
</item 4>

<item 5>
English Springer Spaniel
The English Springer Spaniel is a breed of gun dog in the Spaniel family traditionally used for flushing and retrieving game.

 It is an affectionate, excitable breed with a typical lifespan of twelve to fourteen years.

 They are very similar to the Welsh Springer Spaniel and are descended from the Norfolk or Shropshire Spaniels of the mid-19th century; the breed has diverged
into separate show and working lines.

 The breed suffers from average health complaints.

 The show-bred version of the breed has been linked to "rage syndrome", although the disorder is very rare.

 It is closely related to the Welsh Springer Spaniel and very closely to the English Cocker Spaniel; less than a century ago, springers and cockers would come
from the same litter.

 The smaller "cockers" hunted woodcock while the larger littermates were used to flush, or "spring," game.

 In 1902, The Kennel Club recognized the English Springer Spaniel as a distinct breed.

 They are used as sniffer dogs on a widespread basis.

 The term "Springer" comes from the historic hunting role, where the dog would flush (spring) birds into the air.
</item 5>

<item 6>
Teddy Roosevelt Terrier
The Teddy Roosevelt Terrier is a small to medium-sized American hunting terrier.

 Lower-set with shorter legs, more muscular, and heavier bone density than its cousin the American Rat Terrier.

 There is much diversity in the history of the Teddy Roosevelt Terrier breed and it shares a common early history with the American Rat Terrier, Fox Paulistinha
and Tenterfield Terrier.

 It is said the Rat Terrier background stems from the terriers or other dogs that were brought over by early English and other working class immigrants.

 Since the breed was a farm, hunting and utility dog there was little to no planned breeding other than breeding dogs with agreeable traits to each other in
order to produce the desired work ethic in the dog.

 It is assumed that the Feist (dog), Bull Terrier, Smooth Fox Terrier, Manchester Terrier, Whippet, Italian Greyhound, the now extinct English White Terrier,
Turnspit dog and or Wry Legged Terrier all share in the Teddy Roosevelt Terrier's ancestry.

 These early Ratting Terriers were then most likely bred to the Beagle or Beagle cross bred dogs (for increased scenting ability) and other dogs.
</item 6>

<item 7>
West Siberian Laika
The West Siberian Laika or "WSL", is a breed of hunting dog and a breed of spitz type.

 Russian publications indicate that the term West Siberian Laika loosely applied to hunting dogs originating with the Mansi and Khanty people in Ural and West
Siberia, but there were no standards or registrations of WSL as such until 1930.

 Then WWll disrupted it for a while, but "systematic breeding with registrations" resumed after the war ended, in 1946.

 This was the time the breed began taking modern shape.

 Before that hunters only knew of Mansi Laika and Khanty Laika.

 In early 1960 many hunters in Ural still preferred the term Mansi Laika, when speaking of West Siberian Laika.

 In Russian language, the term Laika originated from the word "layat" that means to bark.

 The word Laika simply means "barker".

 Any hunting Laika is a bark pointer (pointing at animal of interest by barking and staying with the animal ).

 It is a versatile dog depending on use and environment, but in certain parts of the country they have become more specialized.
</item 7>

<item 8>
Podenco Canario
Podenco Canario (In English: "Canary Islands Hound", "Canarian Warren Hound") is a breed of dog originally from the Canary Islands.

 The Podenco Canario is still used in the Canary Islands today in packs as a hunting dog, primarily used for rabbit hunting.

 The word "podenco" is Spanish for "hound".

 "Canario" means "Canarian" or "of the Canaries".
</item 8>

<item 9>
American Eskimo Dog
The American Eskimo Dog is a breed of companion dog originating in Germany.

 The American Eskimo is a member of the Spitz family.

 The breed's progenitors were German Spitz, but due to anti-German prejudice during the First World War, it was renamed "American Eskimo Dog".

 Although modern American Eskimos have been exported as German Spitz Gross (or Mittel, depending on the dog's height), the breeds have diverged and the
standards are significantly different.

 In addition to serving as a watchdog and companion, the American Eskimo Dog also achieved a high degree of popularity in the United States in the 1930s and
1940s as a circus performer.
</item 9>

<item 10>
Wire Fox Terrier
The Wire Fox Terrier is a breed of dog, one of many terrier breeds.

 It is a fox terrier, and although it bears a resemblance to the smooth fox terrier, they are believed to have been developed separately.
</item 10>

<item 11>
Chien Français Blanc et Noir
The Chien Français Blanc et Noir (FCI No.220) translated into English as the French White and Black Hound, is a breed of dog of the scenthound type, originating
in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 11>

<item 12>
German Spitz (Klein)
The German Spitz Klein is a breed of dog of the German Spitz type.

 They are usually classed as a toy or utility breed.
</item 12>

<item 13>
Fox Terrier
Fox Terriers are two different breeds of the terrier dog type: the Smooth Fox Terrier and the Wire Fox Terrier.

 Both of these breeds originated in the 19th century from a handful of dogs who are descended from earlier varieties of British terriers, and are related to
other modern white terrier breeds.

 In addition, a number of breeds have diverged from these two main types of fox terrier and have been recognised separately, including the Jack Russell Terrier,
Miniature Fox Terrier and Rat Terrier.

 The Wire and Smooth Fox Terriers share similar characteristics, the main differences being in the coat and markings.

 They have been successful in conformation shows, more prominently in America than their homeland.
</item 13>

<item 14>
Braque Francais
The Braques français are hunting dogs, from a very old type of gun dog used for pointing the location of game birds for a hunter.

 There are two breeds of Braque français, both from the south of France, the Braque français, type Gascogne (French Pointing Dog - Gascogne type, larger size)
and the Braque français, type Pyrénées (French Pointing Dog - Pyrenean type, smaller size) They are popular hunting dogs in France, but are seldom seen
elsewhere.
</item 14>

<item 15>
Warren Hound
Warren Hound refers to the group of Mediterranean hare-hunting dogs.

 In Spanish, this kind of breeds are called "podencos" and in Portuguese, "podengos".

 Generally speaking, a warren hound has erect ears, a smooth (or in some cases, wire) coat and a whip-like tail.

 However, there are some exceptions: for instance, the Cretan Hound has usually rose-ears and a curly or curved tail, while the Barrocal Algarvio is
long-haired.

 Unlike hounds or sighthounds which rely on just one sense, warren hounds tend to work with three senses: smell, sight and hearing.
</item 15>

<item 16>
Welsh Springer Spaniel
The Welsh Springer Spaniel is a breed of dog and a member of the spaniel family.

 Thought to be comparable to the old Land Spaniel, they are similar to the English Springer Spaniel and historically have been referred to as both the Welsh
Spaniel and the Welsh Cocker Spaniel.

 They were relatively unknown until a succession of victories in dog trials by the breed increased its popularity.

 Following recognition by The Kennel Club in 1902, the breed gained the modern name of Welsh Springer Spaniel.

 The breed's coat only comes in a single colour combination of white with red markings, usually in a piebald pattern.

 Loyal and affectionate, they can become very attached to family members and are wary of strangers.

 Health conditions are limited to those common among many breeds of dog, although they are affected more than average by hip dysplasia and some eye conditions.

 They are a working dog, bred for hunting, and while not as rare as some varieties of spaniel, they are rarer than the more widely known English Springer
Spaniel with which they are sometimes confused.
</item 16>

<item 17>
Signal Circuit of Halleston
Signal Circuit of Halleston was a Wire Fox Terrier and winner of the 1926 Westminster Kennel Club Dog Show.

 This was the 50th Westminster show, and the fourth Fox Terrier to win best in show.
</item 17>

<item 18>
Teddy Roosevelt Terrier
Maximizing the influences from these various breeds provides the modern Teddy Roosevelt Terrier with a keen sense of awareness and prey drive, an acute sense of
smell and a very high intellect.

 Although they tend to be aloof with strangers they are devoted companion dogs with a strong desire to please and be near their owners side at all times.
</item 18>

<item 19>
Cretan Hound
The Kritikos Lagonikos (Cretan Hound) (Greek:Kρητικός Λαγωνικός) is a hunting breed of dog from the island of Crete, in Greece.

 It is considered
</item 19>

<item 20>
Caesar (dog)
Caesar (1898–1914) was a Wire Fox Terrier owned by King Edward VII.

 He was bred in the kennels of Kathleen, Duchess of Newcastle, and became the constant companion of the King.

 After the King's death in 1910, the dog attended the funeral and walked in the procession in prominence ahead of nine kings and other heads of state.

 Caesar has been the subject of paintings, and a hand crafted hardstone model created by the House of Fabergé.
</item 20>
=== END ITEM id=895ed5856e6cf592 ===

=== ITEM id=20ca6d4ed44de5b1 ===
Gold sentences and facts:
Sentence 0: Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.
  Fact 0.0: Xingcheng is a county-level city of southwest Liaoning province, China.
  Fact 0.1: Xingcheng's former name was Ningyuan (宁远).
  Fact 0.2: Xingcheng has a population of approximately 140,000 urban inhabitants.
  Fact 0.3: Xingcheng is located on Liaodong Bay, the northern coast of the Bohai Sea.
Sentence 1:  It covers an area of 2046 square kilometers and has a population of about one million.
  Fact 1.0: Xingcheng covers an area of 2046 square kilometers.
  Fact 1.1: Xingcheng has a population of about one million.

Retrieved items:
<item 1>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 1>

<item 2>
Feng Xingxi
Feng Xingxi (馮行襲) (died July 31, 910), courtesy name Zhengchen (正臣), formally Prince Zhongjing of Changle (長樂忠敬王), was a warlord late in the Chinese dynasty
Tang Dynasty who later became a subject of the succeeding Later Liang.

 He was tall and strong and known as "Green Face Feng" for his green birthmark on his face.
</item 2>

<item 3>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 3>

<item 4>
Dafeng, Yancheng, is a coastal Jiangsu district with 112 km of shoreline, a salt-making history, protected ecosystems, and China’s largest Père David’s deer
reserve. Changle, Fuzhou, Fujian, has extensive land and sea areas, Tang-era origins, and became a district in 2017. Fuzhoucheng is a Liaoning town near
highways, a reservoir, and a bird reserve. Jiangyin dialect is a Taihu Wu
</item 4>

<item 5>
Wei Junxing
Wei Junxing (; born October 1955) is a Chinese politician who spent most of his career in Liaoning province in northeast China.

 In January 2015, Wei was put under investigation by the Communist Party of China's anti-corruption agency.

 Previously he served as Deputy Secretary-general of Liaoning provincial government and the Party Secretary of Kaiyuan, and briefly as Mayor of Jinzhou.
</item 5>

<item 6>
Changle District
(, Foochow Romanized: Diòng-lŏ̤h) is a district located in eastern Fujian province, China.

 Administered by Fuzhou, it occupies a land area of 648 km2 and a sea area of 1327 km2 .

 Changle was established in the sixth year of Emperor Wu-De (623 AD) during the Tang Dynasty, and it became a county-level city on February 18, 1994.

 The district faces East China Sea and is connected to Mawei district by the Min River.

 Due to an increase in businesses, the province is now one of the richest province in China.

 The city was upgraded into a district on August 2017 by a government proposal.
</item 6>

<item 7>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 7>

<item 8>
Qinghe District, Tieling
Qinghe District () is a district of Tieling, Liaoning province, People's Republic of China.

 However, it is located closer to Kaiyuan City than it is to downtown Tieling, which lies 39 km to the southwest.
</item 8>

<item 9>
Linzhou, Henan
Linzhou (), formerly Lin County (林县), is a county-level city in Anyang, Henan, China.

 Adjacent to Shanxi Province and Hebei Province, it is located in the north of Henan Province and at the eastern foot of the Taihang Mountains.

 It covers an area of 2046 square kilometers and has a population of about one million.
</item 9>

<item 10>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 10>

<item 11>
Entries describe Chinese and Korean places, people, and organizations: Pungdo is an inhabited Yellow Sea island in Ansan, South Korea. Liaoning locations
include Pulandian (2,770 km²; 741,230 people), Longkou (620,000), Kaiyuan, Qinghe District, Shuangta, Taiyang, Xingcheng, and Kaiyuan West station. Politicians
Du Zheheng (1910–75), Liaoning’s first governor
</item 11>

<item 12>
Daying County
Daying County () is a county of Sichuan province, China, under the administration of Suining City and in the central part of the Sichuan Basin.

 In 2002, it had a population of 520,000 residing in an area of 703 km2 .

 Daying is remarkable for being the home of the "Chinese Dead Sea", a tourist attraction that is based on a salt lake with 9 times the salinity of the ocean and
which constitutes the largest indoor water park in China.

 The G42 Shanghai–Chengdu Expressway and Dazhou–Chengdu Railway (达成铁路) traverses east–west through the entire length of the county.
</item 12>

<item 13>
Shanxi–Henan–Shandong Railway
The line can accommodate train speeds of up to 120 km/h .

 Cities along route include Lüliang, Liulin, Hongdong, Changzhi and Pingshun in Shanxi; Linzhou, Anyang, Tangyin, Puyang, Hebi, Fan County and Taiqian County in
Henan; Liangshan County, Dongping, Ningyang, Xintai, Laiwu, Yiyuan, Yishui, Ju County, Junan and Rizhao in Shandong.

 The line was built from 2010 to 2014 and operations began on December 30, 2014.
</item 13>

<item 14>
Suining
Suining (; Sichuanese Pinyin: Xunin; Sichuanese pronunciation: ; ) is a prefecture-level city of eastern Sichuan province in Southwest China.

 In 2002, Suining had a population of 658,798.
</item 14>

<item 15>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 15>

<item 16>
Dafeng District
Dafeng () is a coastal district under the administration of Yancheng, Jiangsu province, China.

 Located on the Jiangsu North Plain with a coastline of 112 km , Dafeng was historically one of the largest salt-making areas in China and now is famed for its
well preserved eco-system and numerous national conservation parks.

 The district has the largest national nature reserve for a rare deer species, Père David's Deer or Milu (麋鹿 ) in Chinese.

 It borders the prefecture-level city of Taizhou to the southwest.
</item 16>

<item 17>
Dujiangyan City
Dujiangyan () is a county-level city, a subdivision of Chengdu, the capital of Sichuan Province, People's Republic of China.

 Its north-west region forms a border with sourthern Ngawa Tibetan and Qiang Autonomous Prefecture.

 It has an area of 1208 km2 and had a population of 600,000 in 2003.
</item 17>

<item 18>
Du Zheheng
Du Zheheng () (1910–1975) was a People's Republic of China politician.

 He was born in Kaiyuan, Liaoning.

 In 1936, after attending Northeastern University, he went to Xi'an to participate in the Xi'an Incident.

 In 1937, he joined the Communist Party of China.

 During the Second Sino-Japanese War, he was a member of the Eighth Route Army, active in Hebei, Shanxi, Shandong and Henan Provinces.

 He was Secretary of Liaobei Province and vice-chairman of Liaodong (also called Andong Province).

 In 1950, he joined the People's Volunteer Army in the Korean War.

 Upon his return to China, he was agricultural minister for the Northeast Greater Administrative Area.

 In 1954, upon the dissolution of the greater administrative areas, he was made the 1st governor of his home province.
</item 18>

<item 19>
Ezhou
Ezhou () is a prefecture-level city in eastern Hubei Province, China.

 As of the 2010 census, the city had a population of 1,048,668, of which 668,727 lived in the core Echeng District.

 The Ezhou - Huanggang built-up ("or metro") area was home to 1,035,496 inhabitants from the Echeng and Huangzhou, Huanggang Districts.
</item 19>

<item 20>
Huan River
The Huan River (), or Anyang River (安阳河), is a river in Henan, China, and part of the Hai River basin.

 The river rises north of Linzhou in northwestern Henan, and joins the Wei River near Neihuang in the northeast of the province.
</item 20>
=== END ITEM id=20ca6d4ed44de5b1 ===

=== ITEM id=d8ab7648926a5137 ===
Gold sentences and facts:
Sentence 0: The City Heiress is a play by Aphra Behn produced in 1682.
  Fact 0.0: The City Heiress is a play by Aphra Behn.
  Fact 0.1: The City Heiress was produced in 1682.
Sentence 1: Aphra Behn ( ; 14 December 1640?
  Fact 1.0: Aphra Behn's birth date is listed as 14 December 1640, marked with a question mark as uncertain.
Sentence 2:  (baptismal date)–16 April 1689) was a British playwright, poet, translator and fiction writer from the Restoration era.
  Fact 2.0: The 14 December 1640 date for Aphra Behn is a baptismal date.
  Fact 2.1: Aphra Behn died on 16 April 1689.
  Fact 2.2: Aphra Behn was a British playwright.
  Fact 2.3: Aphra Behn was a poet.
  Fact 2.4: Aphra Behn was a translator.
  Fact 2.5: Aphra Behn was a fiction writer.
  Fact 2.6: Aphra Behn was from the Restoration era.

Retrieved items:
<item 1>
Betty Ann Davies
Betty Ann Davies (24 December 1910 – 14 May 1955) was a British stage and film actress active from the 1920s to the 1950s.

 She died young in 1955 aged 44 following an operation.

 Miss Davies made her first stage appearance at the Palladium in a revue in 1924.

 The following year she joined Cochran's Young Ladies in revues such as "One Dam Thing After Another" and "This Year of Grace".

 Betty Ann Davies enjoyed a long and distinguished West End career which included "The Good Companions" 1934, "Morning Star" 1942, and "Blithe Spirit" 1943.

 Her outstanding stage triumph was in the role of Blanche du Bois, which she took over from Vivien Leigh, in the original West End production of " A Streetcar
Named Desire".

 Miss Davis appeared in 38 films, and was active in TV at the time of her death.

 She left one son Brook Blackford.
</item 1>

<item 2>
High Stakes (1931 film)
High Stakes is a 1931 American Pre-Code comedy drama produced and released by RKO Pictures.

 The picture was directed by Lowell Sherman who also stars and marks the last starring screen appearance of silent screen diva Mae Murray.

 It is based on a 1924 Broadway play that starred Sherman playing the same role he plays in this film.
</item 2>

<item 3>
Dana Ivey
Dana Robins Ivey (born August 12, 1941) is an American actress.

 She is a five-time Tony Award nominee for her work on Broadway, and won the 1997 Drama Desk Award for Outstanding Featured Actress in a Play for her work in
both "Sex and Longing" and "The Last Night of Ballyhoo".

 Her film appearances include "The Color Purple" (1985), "Dirty Rotten Scoundrels" (1988), "The Addams Family" (1991), "Two Weeks Notice" (2002), "Rush Hour 3"
(2007) and "The Help" (2011).
</item 3>

<item 4>
Lillian Hellman
Lillian Florence Hellman (June 20, 1905 – June 30, 1984) was an American dramatist and screenwriter known for her success as a playwright on Broadway, as well
as her left-wing sympathies and political activism.

 She was blacklisted after her appearance before the House Committee on Un-American Activities (HUAC) at the height of the anti-communist campaigns of 1947–52.

 Although she continued to work on Broadway in the 1950s, her blacklisting by the American film industry caused a drop in her income.

 Many praised Hellman for refusing to answer questions by HUAC, but others believed, despite her denial, that she had belonged to the Communist Party.
</item 4>

<item 5>
The Autumn Garden
The Autumn Garden is a 1951 play by Lillian Hellman.

 The play is set in September, 1949 in a summer home in a resort on the Gulf of Mexico, about 100 miles from New Orleans.

 The play is a study of the defeats, disappointments and diminished expectations of people reaching middle age.

 For inspiration, Hellman drew on her memories of her time in her aunts' boardinghouse.

 Dashiell Hammett, who had been Hellman's lover for 20 years, helped her write the play and received 15 percent of the royalties.

 Of all Hellman's plays it was her favorite.
</item 5>

<item 6>
Sheila Levine Is Dead and Living in New York
Sheila Levine Is Dead and Living in New York is a 1975 film directed by Sidney J. Furie, about a shy young woman who moves to New York City and falls in love
with the boyfriend of her extroverted roommate.

 The film was co-written by Kenny Solms and Gail Parent, and based on her novel.

 The film was shot on location in New York City.
</item 6>

<item 7>
Elswyth Thane
Helen Elswyth Thane Ricker Beebe (May 16, 1900 – July 31, 1984) was an American romance novelist.

 Born in Burlington, Iowa, she was the daughter of a local teacher and high school principal.

 The family moved to New York City in 1918, and "Helen Ricker" changed her name to "Elswyth Thane".

 She began working as a freelance writer in the 20s, and became a newspaper writer and a Hollywood screenwriter.

 Her first novel, "Riders of the Wind", was published in 1926.

 Her novel, "The Tudor Wench", about Elizabeth I of England, was made into a play.

 She was a collector of scarves.
</item 7>

<item 8>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 8>

<item 9>
The Last Mile (play)
The Last Mile is a Broadway play by John Wexley that ran for 289 performances from February 13, 1930 to October 1930 at the Sam H. Harris Theatre.

 It was produced by Herman Shumlin and staged by Chester Erskine.

 It is set in the death row wing of a prison.

 The lead role of John "Killer" Mears was first played by Spencer Tracy, and it was the role that bought him to the attention of Hollywood.

 It was later played for a time by Clark Gable.

 The play was adapted into a 1932 film starring Preston Foster and into a 1959 film starring Mickey Rooney.
</item 9>

<item 10>
J. California Cooper
Joan Cooper (November 10, 1931, Berkeley, California – September 20, 2014, Seattle, Washington), known by her pen name, J. California Cooper, was an American
playwright and author.

 She wrote 17 plays and was named Black Playwright of the Year in 1978 for her play "Strangers".
</item 10>

<item 11>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 11>

<item 12>
Lowell Sherman
Lowell J. Sherman (October 11, 1885 – December 28, 1934) was an American actor and film director.

 At a time when it was highly unusual, he was both the actor and director on several films in the early 1930s, before completely transitioning to the role of
director.

 At the height of his career, after scoring huge successes with his direction of the films "She Done Him Wrong" and "Morning Glory" (which starred Mae West and
won her first Academy Award for Katharine Hepburn respectively), he succumbed to pneumonia after a brief illness.
</item 12>

<item 13>
Aphra Behn
Aphra Behn ( ; 14 December 1640?

 (baptismal date)–16 April 1689) was a British playwright, poet, translator and fiction writer from the Restoration era.

 As one of the first English women to earn her living by her writing, she broke cultural barriers and served as a literary role model for later generations of
women authors.

 Rising from obscurity, she came to the notice of Charles II, who employed her as a spy in Antwerp.

 Upon her return to London and a probable
</item 13>

<item 14>
Marc Blitzstein
Marcus Samuel Blitzstein (March 2, 1905January 22, 1964), was an American composer, lyricist, and librettist.

 He won national attention in 1937 when his pro-union musical "The Cradle Will Rock", directed by Orson Welles, was shut down by the Works Progress
Administration.

 He is known for "The Cradle Will Rock" and for his Off-Broadway translation/adaptation of "The Threepenny Opera" by Bertolt Brecht and Kurt Weill.

 His works also include the opera "Regina", an adaptation of Lillian Hellman's play "The Little Foxes"; the Broadway musical "Juno", based on Seán O'Casey's
play "Juno and the Paycock"; and "No for an Answer".

 He completed translation/adaptations of Brecht's and Weill's musical play "Rise and Fall of the City of Mahagonny" and of Brecht's play "Mother Courage and Her
Children" with music by Paul Dessau.
</item 14>

<item 15>
The City Heiress
The City Heiress is a play by Aphra Behn produced in 1682.

 The play conforms to the general rules of Restoration comedy, but it also keeps Behn's own highly Royalist political point of view.
</item 15>

<item 16>
Lillian Hellman: An Imperious Life
Lillian Hellman: An Imperious Life is a 2014 book by Dorothy Gallagher.

 It is a critical biography of the American playwright and writer Lillian Hellman.
</item 16>

<item 17>
The Heiress (1786 play)
The Heiress is a comedy play by the British playwright and soldier John Burgoyne.

 The play debuted at the Drury Lane Theatre on 14 January 1786.

 It concerns the engagement of Lord Gayville to Miss Alscrip, a fashionable woman he believes to be an heiress.

 Gayville later discovers that the woman who really stands to inherit the fortune is his true love Miss Clifford.

 The play was an enormous success, running for 31 performances in its initial season and being revived again the following year.

 The play was initially anonymous, but Burgoyne was soon widely reported to be the author and he acknowledged this after the play's debut.
</item 17>

<item 18>
Maurice Browne
Maurice Browne (12 February 1881 – 21 January 1955), born in Reading, England, was best known as a theater producer in the United States and the UK.

 The Cambridge-educated Browne was also a poet, actor, and theater director.

 He has been credited, along with his then-wife Ellen Van Volkenburg, with being the founder of the Little Theatre Movement in America through his work with the
Chicago Little Theatre.

 Browne and Van Volkenburg went on to found the department of drama at the Cornish School in Seattle in 1918, now Cornish College of the Arts.

 Browne's greatest triumph came in 1929 when he produced "Journey's End", by R. C. Sherriff in London.
</item 18>

<item 19>
He Knew Women
He Knew Women is a 1930 American comedy film, directed by Hugh Herbert, from a screenplay by him and William B. Jutte, which was adapted from S. N. Behrman's
1927 play "The Second Man".

 It starred Lowell Sherman and Alice Joyce, in her second to last film role.

 The film just broke even.
</item 19>

<item 20>
Graph query row:
person: Aphra Behn
year_of_death: 16 April 1689
relationship: CREATED_BY
creative_work: The City Heiress
</item 20>
=== END ITEM id=d8ab7648926a5137 ===

=== ITEM id=b40111a4f562d855 ===
Gold sentences and facts:
Sentence 0: At the Council , following advice offered by Simon Peter ( Acts 15 : 7 -- 11 and Acts 15 : 14 ) , Barnabas and Paul gave an account of their ministry among the gentiles ( Acts 15 : 12 ) , and the apostle James quoted from the words of the prophet Amos ( Acts 15 : 16 -- 17 , quoting Amos 9 : 11 -- 12 ) . James added his own words to the quotation : `` Known to God from eternity are all His works '' and then submitted a proposal , which was accepted by the Church and became known as the Apostolic Decree :
  Fact 0.0: Simon Peter offered advice at the Council, recorded in Acts 15:7-11 and Acts 15:14.
  Fact 0.1: Barnabas and Paul gave an account of their ministry among the gentiles at the Council, recorded in Acts 15:12.
  Fact 0.2: The account given by Barnabas and Paul followed advice offered by Simon Peter.
  Fact 0.3: The apostle James quoted from the words of the prophet Amos, recorded in Acts 15:16-17.
  Fact 0.4: The apostle James quoted Amos 9:11-12.
  Fact 0.5: James added his own words to the quotation: 'Known to God from eternity are all His works'.
  Fact 0.6: James submitted a proposal.
  Fact 0.7: The proposal was accepted by the Church.
  Fact 0.8: The proposal became known as the Apostolic Decree.

Retrieved items:
<item 1>
Council of Jerusalem
Jump up ^ Acts 15 : 1 -- 2 Jump up ^ Acts 15 : 5 Jump up ^ Gill , J. , Gill 's Exposition of the Whole Bible http://biblehub.com/commentaries/gill/acts/15.htm
accessed 13 September 2015 Jump up ^ Acts 15 : 18 Jump up ^ Apostolic Presbyterianism -- by William Cunningham and Reg Barrow Jump up ^ Robert McQueen Grant
Augustus to Constantine : the rise and triumph of Christianity in the Roman World Louisville : Westminster John Knox , 2004 , p. iv `` According to Acts 21 : 25
, the elders at Jerusalem were still concerned with observance of them when Paul last '' Jump up ^ Paul Barnett Jesus & the Rise of Early Christianity : A
History of New Testament p. 292 `` He chided Paul later for his failure to require the Gentiles to observe the decree ( Acts 21 : 25 ) .
</item 1>

<item 2>
Council of Jerusalem
Council of Jerusalem - wikipedia Council of Jerusalem Jump to : navigation , search This article is about the first century Council of early Christianity . For
other uses , see Jerusalem Council . Council of Jerusalem Date c. 50 Accepted by most Christian denominations Next council Ancient church councils (
pre-ecumenical ) President unspecified , but presumably James the Just and perhaps Simon Peter Topics Controversy of circumcision and the validity of the Law of
Moses . Documents and statements Excerpts from New Testament ( Acts of Apostles and perhaps Epistle to the Galatians ) . Chronological list of Ecumenical
councils Part of a series on Ecumenical councils of the Catholic Church Renaissance depiction of the Council of Trent Antiquity ( c.
</item 2>

<item 3>
Council of Jerusalem
^ There are two major versions of Acts : Alexandrian and Western ; with preference generally given to the Alexandrian , see Bruce Metzger 's Textual Commentary
on the Greek New Testament which has for the Western 15 : 2 , `` for Paul spoke maintaining firmly that they should stay as they were when converted ; but those
who had come from Jerusalem ordered them , Paul and Barnabas and certain others , to go up to Jerusalem to the apostles and elders that they might be judged
before them about this question . '' ^ According to Bruce Metzger 's Textual Commentary on the Greek New Testament : `` the Apostolic Decree ( 15.29 , 15.20 ,
21.25 ) ... contain many problems concerning text and exegesis '' ; `` it is possible ... ( fornication means ) marriage within the prohibited Levitical Degrees
( Leviticus 18 : 6 -- 18 ) , which the rabbis described as `` forbidden for porneia '' , or mixed marriages with pagans ( Numbers 25 : 1 ; also compare
2Corinthians 6.14 ) ,
</item 3>

<item 4>
Council of Jerusalem
The council decided that Gentile converts to Christianity were not obligated to keep most of the Law of Moses , including the rules concerning circumcision of
males . The Council did , however , retain the prohibitions on eating blood , meat containing blood , and meat of animals not properly slain , and on
fornication and idolatry , sometimes referred to as the Apostolic Decree or Jerusalem Quadrilateral . Accounts of the council are found in Acts of the Apostles
chapter 15 ( in two different forms , the Alexandrian and Western versions ) and also possibly in Paul 's letter to the Galatians chapter 2 . Some scholars
dispute that Galatians 2 is about the Council of Jerusalem ( notably because Galatians 2 describes a private meeting ) while other scholars dispute the
historical reliability of the Acts of the Apostles . Contents ( hide ) 1 Historical background 2 Issues and outcome 3 Historicity 4 Interpreting the Council 's
decision 4.1 Modern interpretation 4.1.
</item 4>

<item 5>
Council of Jerusalem
At the Council , following advice offered by Simon Peter ( Acts 15 : 7 -- 11 and Acts 15 : 14 ) , Barnabas and Paul gave an account of their ministry among the
gentiles ( Acts 15 : 12 ) , and the apostle James quoted from the words of the prophet Amos ( Acts 15 : 16 -- 17 , quoting Amos 9 : 11 -- 12 ) . James added his
own words to the quotation : `` Known to God from eternity are all His works '' and then submitted a proposal , which was accepted by the Church and became
known as the Apostolic Decree : It is my judgment , therefore , that we should not make it difficult for the Gentiles who are turning to God . Instead we should
write to them , telling them to abstain from food polluted by idols , from sexual immorality , from the meat of strangled animals and from blood . For the law
of Moses has been preached in every city from the earliest times and is read in the synagogues on every Sabbath .
</item 5>

<item 6>
Council of Jerusalem
See also Biblical law directed at non-Jews , Seven Laws of Noah , Biblical law in Christianity , and the Ten Commandments in Christianity . The writer of Acts
gives an account of a restatement by James and the elders in Jerusalem of the contents of the letter on the occasion of Paul 's final Jerusalem visit ,
immediately prior to Paul 's arrest at the temple , recounting : `` When we had come to Jerusalem , the brothers received us gladly . On the following day Paul
went in with us to James , and all the elders were present . '' ( Acts 21 : 17 -- 18 , ESV ) The elders then proceed to notify Paul of what seems to have been a
common concern among Jewish believers , that he was teaching Diaspora Jewish converts to Christianity `` to forsake Moses , telling them not to circumcise their
children or walk according to our customs . '' They remind the assembly that , `` as for the Gentiles who have believed , we have sent a letter with our
judgment that they should abstain from what has been sacrificed to idols , and from blood , and from what has been strangled , and from sexual immorality '' .
</item 6>

<item 7>
Council of Jerusalem
, Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) .
Cambridge University Press . Jump up ^ `` Paul 's account of the Jerusalem Council in Galatians 2 and the account of it recorded in Acts have been considered by
some scholars as being in open contradiction . '' , Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early
Roman Period '' , volume 3 , p. 744 ( 2008 ) . Cambridge University Press . Jump up ^ `` There is a very strong case against the historicity of Luke 's account
of the Apostolic Council '' , Esler , `` Community and Gospel in Luke - Acts : The Social and Political Motivations of Lucan Theology '' , p. 97 ( 1989 ) .
Cambridge University Press . Jump up ^ `` The historicity of Luke 's account in Acts 15 has been questioned on a number of grounds . ''
</item 7>

<item 8>
Council of Jerusalem
Paul writes of laying his gospel before the others `` privately '' , not in a Council . It has been argued that Galatians was written as Paul was on his way to
the Council ( see Paul the Apostle ) . Raymond E. Brown in his Introduction to the New Testament argues that they ( Acts 15 and Galatians 2 ) are the same event
but each from a different viewpoint with its own bias . Jump up ^ Jewish Encyclopedia : Circumcision : In Apocryphal and Rabbinical Literature : `` Contact with
Grecian life , especially at the games of the arena ( which involved nudity ) , made this distinction obnoxious to the Hellenists , or antinationalists ; and
the consequence was their attempt to appear like the Greeks by epispasm ( '' making themselves foreskins `` ; I Macc . i . 15 ; Josephus , `` Ant . '' xii. 5 ,
§ 1 ; Assumptio Mosis , viii. ; I Cor . vii. 18 ; Tosef. , Shab . xv. 9 ; Yeb . 72a , b ; Yer .
</item 8>

<item 9>
Council of Jerusalem
He rather attempts to persuade them by appealing to the care they should have for other believers who might not feel so free . From its position of dominance ,
due in part to its leadership by James , the Jerusalem Church suffered first persecution and eventual decline , but never total elimination ( see for example
Orthodox Patriarch of Jerusalem and Jerusalem in Christianity and Pentarchy ) . The question of the relationship with Jews and Jewish Christians continued for
some time , indeed it is still debated today . Modern interpretation ( edit ) Jewish Encyclopedia : New Testament -- Spirit of Jewish Proselytism in
Christianity states : For great as was the success of Barnabas and Paul in the heathen world , the authorities in Jerusalem insisted upon circumcision as the
condition of admission of members into the church , until , on the initiative of Peter , and of James , the head of the Jerusalem church , it was agreed that
acceptance of the Noachian Laws -- namely , regarding avoidance of idolatry , fornication , and the eating of flesh cut from a living animal -- should be
demanded of the heathen desirous of entering the Church .
</item 9>

<item 10>
Council of Jerusalem
Paul delivered the letter from the Jerusalem meeting expressing James 's decree , but only to churches in Syria , Cilicia and Galatia ... Paul did not impose
the food requirements for the kosher - killed meat and against the idol - sacrificed meat upon the Corinthians '' Jump up ^ 1 Corinthians : a new translation
Volume 32 Anchor Bible William Fridell Orr , James Arthur Walther -- 1976 `` Paul 's openness regarding dietary restrictions raises again the question of the
connection with the decrees of the council at Jerusalem ( Acts 15 : 29 ; Introduction , pp. 63 -- 65 ) . There is no hint here of an apostolic decree involving
food . '' Jump up ^ Gordon D. Fee The First Epistle to the Corinthians 1987 p480 `` Paul 's `` rule '' for everyday life in Corinth is a simple one : `` Eat
anything sold in the meat market '' '' Jump up ^ `` In spite of the presence of discrepancies between these two accounts , most scholars agree that they do in
fact refer to the same event . '' , Paget , `` Jewish Christianity '' , in Horbury , et al.
</item 10>

<item 11>
Council of Jerusalem
Authorship and development ( show ) Authorship Dating Hebrew canon Old Testament canon New Testament canon Documentary hypothesis Mosaic authorship Pauline
epistles Petrine epistles Johannine works Translations and manuscripts ( show ) Samaritan Torah Dead Sea scrolls Masoretic Text Targumim Peshitta Septuagint
Vulgate Gothic Bible Vetus Latina Luther Bible English Bibles Biblical studies ( show ) Archeology Artifacts Dating Historicity Internal consistency People
Places Names Novum Testamentum Graece Documentary hypothesis Synoptic problem NT textual categories Biblical criticism Historical Textual Source Form Redaction
Canonical Interpretation ( show ) Hermeneutics Pesher Midrash Pardes Allegorical interpretation Literalism Prophecy Inspiration Perspectives ( show ) Gnostic
Islamic Qur'anic Muhammad Inerrancy Infallibility Criticism of the Bible Outline of Bible - related topics Bible book Bible portal The Council of Jerusalem or
Apostolic Council was held in Jerusalem around AD 50 . It is unique among the ancient pre-ecumenical councils in that it is considered by Catholics and Orthodox
to be a prototype and forerunner of the later ecumenical councils and a key part of Christian ethics .
</item 11>

<item 12>
Council of Jerusalem
No one will pretend that the disciplinary enactments of any council , even though it be one of the undisputed Ecumenical Synods , can be of greater and more
unchanging force than the decree of that first council , held by the Holy Apostles at Jerusalem , and the fact that its decree has been obsolete for centuries
in the West is proof that even Ecumenical canons may be of only temporary utility and may be repealed by disuse , like other laws . '' ^ Hillel the Elder when
asked by a Gentile to teach the whole Torah while standing on one foot cited the negative form of the Golden Rule , also cited in Tobit 4 : 15 . Jesus in
Matthew 7 : 12 , part of the Sermon on the Mount , cited the positive form as summary of the `` Law and Prophets . '' ^ Whether or not Galatians 2 : 1 -- 10 is
a record of the Council of Jerusalem or a different event is not agreed . Paul writes of laying his gospel before the others `` privately , '' not as in a
Council .
</item 12>

<item 13>
Council of Jerusalem
Paul writes of laying his gospel before the others `` privately , '' not as in a Council . It has been argued that Galatians was written as Paul was on his way
to the Council ( see Paul the Apostle ) . Raymond E. Brown in Introduction to the New Testament argues that they are the same event but each from a different
viewpoint with its own bias . ^ Acts 16 says Paul personally circumcised Timothy , even though his father was Greek , because his mother was a Jewish believer ,
i.e. a Jewish Christian . ^ Some took `` freedom in Christ '' to mean lawlessness , for example , Acts 21 : 21 . ^ Possibly a reference to the Ebionites ^ Acts
15 : 19 ^ Hans Conzelmann ^ Christopher Rowland , Christian Origins ( SPCK 1985 ) p. 234 References ( edit ) Jump up ^ Whether or not Galatians 2 : 1 -- 10 is a
record of the Council of Jerusalem or a different event is not agreed . Paul writes of laying his gospel before the others `` privately '' , not in a Council .
</item 13>

<item 14>
Council of Jerusalem
of Pisidia Antioch of Syria Asia Assos Atalia Athens Berea Bithynia Caesarea Cenchrea Chios Cilicia Corinth Cos Creta Cyprus Derbe Ephesus Forum Appii Galatia
Iconium Italy Jerusalem Lycaonia Lystra Macedonia Malta Mytilene Miletus Mysia Neapolis Paphos Pamphilia Patara Perga Philippi Phrygia Pisidia Pontus Ptolemais
Puteoli Regium Rodos Rome Salamis Samos Samothrace Seleucia Syracuse Syria Thessalonica Thyatira Tyre Three Taverns Troas People Aeneas Agabus Agrippa Agrippa
II Ananias ( Judaea ) Ananias ( Damascus ) Ananias ben Nebedeus Apollos Aquila Aristarchus Bar - jesus Barnabas Berenice Blastus Cornelius Demetrius Dionysius
Dorcas Drusilla Ethiopian eunuch Eutychus Felix Festus Gallio Gamaliel James the Just Jason Joseph Barsabbas Judas Barsabbas Judas of Galilee Lucius Luke Lydia
Lysias Manaen ( John ) Mark Mary mother of John Mark Matthias Nicanor Nicholas
</item 14>

<item 15>
Council of Jerusalem
70 ) . Interpreting the Council 's decision ( edit ) See also : Paul the Apostle and Judaism and Early Christianity Part of a series on Jewish Christianity
Figures Jesus John the Baptist Simon Peter Twelve Apostles James , brother of Jesus Simeon of Jerusalem Jude Paul Ancient groups Ebionites Elcesaites Nazarenes
Pejoratives Judaizers Legalists Pauline Christianity Recent groups Hebrew Christian movement Messianic Judaism Saint Thomas Christians Adversity Split of
Christianity and Judaism Paul and Judaism Marcionism Christian anti-semitism Constantine Writings Gospel of Matthew Epistle of James Clementine Didache Liturgy
of St James Book of Elchasai Jewish -- Christian gospels Gospel of the Ebionites Gospel of the Hebrews Gospel of the Nazarenes Issues Aramaic of Jesus Yeshua (
name ) Council of Jerusalem Expounding of the Law Sabbath Quartodecimanism Noahide laws James 's Apostolic Decree was that most Mosaic law , including the
requirement for circumcision of males , was not obligatory for Gentile converts , possibly in order to make it easier for them to join the movement .
</item 15>

<item 16>
Council of Jerusalem
This is the reason why this Council was called by Jesus ' apostle James , who , according to Paul 's account in Galatians 2 : 10 concluded that Paul would not
have to demand his men to become circumcised , and according to Luke 's account in Acts 15 : 13 -- 21 , James not only permitted uncircumcised men to remain in
the group , but he said in closing the Council ( Acts 15 : 19 ) `` We should not trouble the Gentiles who are turning to God . '' As for Orthodox Judaism today
, the rabbis do not believe that Gentiles need to be circumcised , unless they wish to convert to Judaism , which is discouraged . Instead , Gentiles need only
follow the Seven Laws of Noah to be assured of a place in the `` World to Come '' .
</item 16>

<item 17>
Council of Jerusalem
463 ) . Dibelius ' view ( Studies in the Acts of the Apostles ( Engtr 1956 ) , pp. 93 -- 101 ) is that Luke 's treatment is literary - theological and can make
no claim to historical worth. `` , Mounce , `` Apostolic Council '' , in Bromiley ( ed . ) `` The International Standard Bible Encyclopedia '' , volume 1 , p.
200 ( rev . ed. 2001 ) . Wm . B. Eerdmans . Jump up ^ `` There is an increasing trend among scholars toward considering the Jerusalem Council as historical
event . An overwhelming majority identifies the reference to the Jerusalem Council in Acts 15 with Paul 's account in Gal. 2.1 -- 10 , and this accord is not
just limited to the historicity of the gathering alone but extends also to the authenticity of the arguments deriving from the Jerusalem church itself . '' ,
Philip , `` The Origins of Pauline Pneumatology : the Eschatological Bestowal of the Spirit '' , Wissenschaftliche Untersuchungen zum Neuen Testament 2 , Reihe
, p. 205 ( 2005 ) .
</item 17>

<item 18>
Council of Jerusalem
, Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) .
Cambridge University Press . Jump up ^ `` However , numerous scholars have challenged the historicity of the Jerusalem Council as related by Acts , Paul 's
presence there in the manner that Luke describes , the issue of idol - food being thrust on Paul 's Gentile mission , and the historical reliability of Acts in
general . '' , Fotopolous , `` Food Offered to Idols in Roman Corinth : a socio - rhetorical reconsideration '' , pp. 181 -- 182 ( 2003 ) . Mohr Siebeck . Jump
up ^ `` Sahlin rejects the historicity of Acts completely ( Der Messias und das Gottesvolk ( 1945 ) ) . Haenchen 's view is that the Apostolic Council `` is an
imaginary construction answering to no historical reality '' ( The Acts of the Apostles ( Engtr 1971 ) , p. 463 ) .
</item 18>

<item 19>
Council of Jerusalem
In the view of some scholars , the reminder of James and the elders here is an expression of concern that Paul was not fully teaching the decision of the
Jerusalem Council 's letter to Gentiles , particularly in regard to non-strangled kosher meat , which contrasts with Paul 's advice to Gentiles in Corinth , to
`` eat whatever is sold in the meat markets '' ( 1 Corinthians 10 : 25 ) . Historicity ( edit ) See also : Historical reliability of the Acts of the Apostles
The description of the Apostolic Council in Acts 15 , generally considered the same event described in Galatians 2 , is considered by some scholars to be
contradictory to the Galatians account . The historicity of Luke 's account has been challenged , and was rejected completely by some scholars in the mid to
late 20th century . However , more recent scholarship inclines towards treating the Jerusalem Council and its rulings as a historical event , though this is
sometimes expressed with caution .
</item 19>

<item 20>
Council of Jerusalem
205 ( 2005 ) . Mohr Siebeck . Jump up ^ `` The present writer accepts its basic historicity , i.e. that there was an event at Jerusalem concerning the matter of
the entry of the Gentiles into the Christian community , but would be circumspect about going much further than that . For a robust defence of its historicity ,
see Bauckham , `` James '' , and the relevant literature cited there. `` , Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of
Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) . Cambridge University Press . ^ Jump up to : For a clarification of `` fourfold decree '' vs
`` threefold decree '' , see International Standard Bible Encyclopedia : A-D , 1995 , by Geoffrey W. Bromiley ( `` Apostolic Council '' ) , page 202 . Jump up ^
Bruce M. Metzger , A Textual Commentary on the Greek New Testament , 2nd edn , ( NY : Deutsche Bibelgesellschaft , 1994 ) , 382 .
</item 20>
=== END ITEM id=b40111a4f562d855 ===
