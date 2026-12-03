# Guide rapide Git pour le projet

**Règle d'or :** On ne code **jamais** directement sur `main`. Chacun travaille sur sa branche personnelle, et on fusionne tout proprement à la fin de la séance.

---

## 1. Créer sa branche personnelle (à faire une seule fois)

Avant de commencer à coder, crée ta propre branche à partir de `main` :

1. Vérifie que tu es bien sur `main` et à jour :
   ```bash
   git checkout main
   git pull origin main
   ```
2. Crée ta branche (remplace `ton-prenom` par ton prénom) et bascule dessus :
   ```bash
   git checkout -b ton-prenom
   ```
3. Envoie ta branche sur le dépôt en ligne (GitHub/GitLab) :
   ```bash
   git push -u origin ton-prenom
   ```

> **Astuce :** Pour sauvegarder ton travail régulièrement pendant la séance, utilise simplement :
> ```bash
> git add .
> git commit -m "Description de ce que tu as fait"
> git push
> ```

---

## 2. Fusionner sa branche avec `main` (en fin de séance)

Une fois que ton code fonctionne et que tu veux le mettre en commun avec le reste du groupe :

1. Sauvegarde tes dernières modifications sur ta branche :
   ```bash
   git add .
   git commit -m "Travail de la séance"
   git push
   ```
2. Bascule sur la branche principale et récupère les éventuels ajouts des autres :
   ```bash
   git checkout main
   git pull origin main
   ```
3. Fusionne ta branche dans `main` :
   ```bash
   git merge ton-prenom
   ```
4. Envoie le nouveau `main` en ligne :
   ```bash
   git push origin main
   ```
5. **Important :** Repasse tout de suite sur ta branche perso pour ne pas coder sur `main` par erreur la prochaine fois :
   ```bash
   git checkout ton-prenom
   ```

---

## 3. Mettre à jour sa branche perso quand quelqu'un a modifié `main`

Si un membre du groupe a poussé du code sur `main` et que tu as besoin de récupérer son travail pour continuer à coder sur ta branche :

1. Sauvegarde d'abord ton travail en cours sur ta branche (indispensable avant de changer de branche) :
   ```bash
   git add .
   git commit -m "Sauvegarde avant mise à jour"
   ```
2. Va sur `main` et télécharge les nouveautés :
   ```bash
   git checkout main
   git pull origin main
   ```
3. Retourne sur ta branche personnelle :
   ```bash
   git checkout ton-prenom
   ```
4. Intègre les nouveautés de `main` dans ta branche :
   ```bash
   git merge main
   ```

---

## En cas de conflit lors d'un `merge`

Pas de panique ! Un conflit arrive simplement quand deux personnes ont modifié les mêmes lignes d'un même fichier.

1. Git t'indique dans le terminal quel(s) fichier(s) pose(nt) problème.
2. Ouvre le fichier dans ton éditeur (VS Code le surligne en couleur et propose des boutons pour choisir).
3. Choisis le code à garder et supprime les balises de conflit (`<<<<<<<`, `=======`, `>>>>>>>`).
4. Valide la résolution :
   ```bash
   git add .
   git commit -m "Résolution conflit"
   ```